// Graph-only exact metrics and fixed-source approximations; no training data.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <vector>
#include <map>
using namespace std;
using Clock=chrono::steady_clock;
int main(int argc,char**argv){try{
 if(argc!=3)throw runtime_error("usage: metrics input.bin output.bin");
 ifstream f(argv[1],ios::binary);int64_t n64,m64,k64;f.read((char*)&n64,8);f.read((char*)&m64,8);f.read((char*)&k64,8);
 int n=n64,k=k64;vector<int64_t> ptr(n+1);vector<int32_t> ix(m64),sources(k);f.read((char*)ptr.data(),8*(n+1));f.read((char*)ix.data(),4*m64);f.read((char*)sources.data(),4*k);if(!f)throw runtime_error("truncated input");
 vector<vector<int>> a(n);vector<int> deg(n);for(int i=0;i<n;i++){a[i].assign(ix.begin()+ptr[i],ix.begin()+ptr[i+1]);deg[i]=a[i].size();}
 vector<double> pr(n,1./n),stationary(n),tri(n,0),bc(n,0),distance_sum(n,0),close(n),ci1(n,0),ci2(n,0),cr(n,0);vector<double> times;
 auto t=Clock::now();auto stamp=[&](){times.push_back(chrono::duration<double>(Clock::now()-t).count());t=Clock::now();};
 double total=0;for(int d:deg)total+=d;for(int i=0;i<n;i++)stationary[i]=deg[i]/total;
 for(int it=0;it<10000;it++){vector<double> y(n,.15/n);for(int u=0;u<n;u++)for(int v:a[u])y[v]+=.85*pr[u]/deg[u];double err=0;for(int i=0;i<n;i++)err+=abs(pr[i]-y[i]);pr.swap(y);if(err<1e-12)break;if(it==9999)throw runtime_error("PageRank convergence");}stamp();
 // Triangle pair co-occurrence equals common-neighbor count per edge.
 vector<int> common(m64,0);
 for(int u=0;u<n;u++)for(int64_t e=ptr[u];e<ptr[u+1];e++){int v=ix[e];if(v<=u)continue;size_t i=0,j=0;int count=0;while(i<a[u].size()&&j<a[v].size()){if(a[u][i]<a[v][j])i++;else if(a[v][j]<a[u][i])j++;else{count++;i++;j++;}}common[e]=count;int64_t rev=ptr[v]+(lower_bound(a[v].begin(),a[v].end(),u)-a[v].begin());common[rev]=count;tri[u]+=.5*count;tri[v]+=.5*count;}stamp();
 // Sample-source Brandes; explicit shortest-path shell distances also feed Closeness.
 vector<int> sampled(n,0);for(int s:sources){sampled[s]=1;vector<int>d(n,-1),order;vector<double>sigma(n,0),delta(n,0);d[s]=0;sigma[s]=1;order.push_back(s);
  for(size_t at=0;at<order.size();at++){int v=order[at];for(int w:a[v]){if(d[w]<0){d[w]=d[v]+1;order.push_back(w);}if(d[w]==d[v]+1)sigma[w]+=sigma[v];}}
  if((int)order.size()!=n)throw runtime_error("disconnected input");for(int i=0;i<n;i++)distance_sum[i]+=d[i];
  for(int j=n-1;j>=0;j--){int w=order[j];if(sigma[w]<=0||!isfinite(sigma[w]))throw runtime_error("bad path count");double coeff=(1+delta[w])/sigma[w];for(int v:a[w])if(d[v]==d[w]-1)delta[v]+=sigma[v]*coeff;if(w!=s)bc[w]+=delta[w];}
 }
 for(int i=0;i<n;i++){bc[i]*=double(n)/k/((n-1.)*(n-2.));close[i]=(k-sampled[i])/distance_sum[i];}stamp();
 // Exact radius-one and radius-two shells; union via stamps, no walk multiplicity.
 vector<int> mark(n,-1);
 for(int u=0;u<n;u++){mark[u]=u;for(int v:a[u]){mark[v]=u;ci1[u]+=deg[v]-1;}ci1[u]*=deg[u]-1;
  for(int v:a[u])for(int w:a[v])if(mark[w]!=u){mark[w]=u;ci2[u]+=deg[w]-1;}ci2[u]*=deg[u]-1;
 }stamp();
 // All triangles belong to S. For triangle-free nodes enumerate all their
 // shortest simple cycles exactly; canonical representation deduplicates S.
 vector<double> diagonal=tri;set<vector<int>> longcycles;map<pair<int,int>,double> extra;
 auto deadline=Clock::now()+chrono::seconds(600);uint64_t visits=0;
 for(int root=0;root<n;root++)if(tri[root]==0&&deg[root]>=2){
  vector<int> label(n,-1),d(n,-1),order;int girth=n+1;
  for(int v:a[root]){label[v]=v;d[v]=1;order.push_back(v);}
  for(size_t at=0;at<order.size();at++){int v=order[at];for(int w:a[v]){if(w==root)continue;if(d[w]<0){d[w]=d[v]+1;label[w]=label[v];order.push_back(w);}else if(label[w]!=label[v])girth=min(girth,d[v]+d[w]+1);}}
  if(girth==n+1)continue;
  // Every shortest cycle through root is root -> neighbor s -> a shortest
  // path in G-root to neighbor target -> root. Its path has girth-2 edges.
  // Enumerate the shortest-path DAG, avoiding exponential dead-end DFS walks.
  for(int source:a[root]){
   vector<int> ds(n,-1),queue(1,source);ds[source]=0;
   for(size_t at=0;at<queue.size();at++){
    int v=queue[at];if(ds[v]>=girth-2)continue;
    for(int w:a[v])if(w!=root&&ds[w]<0){ds[w]=ds[v]+1;queue.push_back(w);}
   }
   for(int target:a[root])if(target>source&&ds[target]==girth-2){
    vector<int> dt(n,-1),back(1,target);dt[target]=0;
    for(size_t at=0;at<back.size();at++){
     int v=back[at];if(dt[v]>=girth-2)continue;
     for(int w:a[v])if(w!=root&&dt[w]<0){dt[w]=dt[v]+1;back.push_back(w);}
    }
    vector<int> path{root,source};
    auto enumerate=[&](auto&&self,int v)->void{
     if((++visits & 65535)==0&&Clock::now()>deadline)throw runtime_error("Cycle Ratio exact enumeration time budget exceeded");
     if(v==target){
      vector<int> cyc=path;int at=min_element(cyc.begin(),cyc.end())-cyc.begin();
      rotate(cyc.begin(),cyc.begin()+at,cyc.end());vector<int> reverse=cyc;
      std::reverse(reverse.begin()+1,reverse.end());if(reverse<cyc)cyc.swap(reverse);
      longcycles.insert(cyc);if(longcycles.size()>2000000)throw runtime_error("Cycle Ratio exact cycle budget exceeded");return;
     }
     for(int w:a[v])if(w!=root&&ds[w]==ds[v]+1&&dt[w]>=0&&ds[w]+dt[w]==girth-2){
      path.push_back(w);self(self,w);path.pop_back();
     }
    };enumerate(enumerate,source);
   }
  }
 }
 for(auto &cyc:longcycles){for(int v:cyc)diagonal[v]++;for(size_t j=0;j<cyc.size();j++)for(size_t l=j+1;l<cyc.size();l++)extra[minmax(cyc[j],cyc[l])]++;}
 for(int u=0;u<n;u++){if(diagonal[u]>0)cr[u]=1;for(int64_t e=ptr[u];e<ptr[u+1];e++)if(common[e])cr[u]+=common[e]/diagonal[ix[e]];}
 for(auto &entry:extra){int u=entry.first.first,v=entry.first.second;cr[u]+=entry.second/diagonal[v];cr[v]+=entry.second/diagonal[u];}stamp();
 ofstream out(argv[2],ios::binary);vector<vector<double>*> columns={&pr,&stationary,&tri,&bc,&close,&ci1,&ci2,&cr};for(auto v:columns)out.write((char*)v->data(),8*n);out.write((char*)times.data(),8*times.size());int64_t nc=longcycles.size();out.write((char*)&nc,8);
 if(!out)throw runtime_error("write failed");cerr<<"nodes="<<n<<" long_cycles="<<nc<<" timings=";for(double s:times)cerr<<s<<",";cerr<<endl;
 return 0;
 }catch(exception&e){cerr<<e.what()<<endl;return 1;}}

