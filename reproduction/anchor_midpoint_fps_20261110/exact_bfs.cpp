// Exact unweighted BFS. Binary input: n,m,mode (int64), CSR pointers/indices
// (int64), seeded priority (mode0/2) or anchor ids (mode1), all int64.
// mode2: FPS candidate followed by floor(nearest_distance/2) downhill steps.
// Output m anchor ids int64 followed by m*n int32 hop distances in columns.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
template<class T> void read(std::ifstream& f,std::vector<T>& v){
 f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T));
 if(!f)throw std::runtime_error("short input");
}
int main(int argc,char** argv){
 try{
  if(argc!=3)throw std::runtime_error("input output required");
  std::ifstream f(argv[1],std::ios::binary);int64_t n,m,mode;
  f.read(reinterpret_cast<char*>(&n),8);f.read(reinterpret_cast<char*>(&m),8);f.read(reinterpret_cast<char*>(&mode),8);
  if(!f||n<1||m<1||m>n||mode<0||mode>2)throw std::runtime_error("invalid size/mode");
  std::vector<int64_t> ptr(n+1);read(f,ptr);
  std::vector<int64_t> ix(ptr.back());read(f,ix);
  std::vector<int64_t> order(mode==1?m:n);read(f,order);
  std::vector<int64_t> rank(n);
  for(int64_t i=0;i<(int64_t)order.size();++i)rank[order[i]]=i;
  std::vector<int64_t> anchors(m);
  std::vector<int32_t> hops(n*m),dist(n),nearest(n,INT32_MAX),queue(n);
  std::vector<bool> chosen(n,false);
  int64_t current=order[0];
  for(int64_t col=0;col<m;++col){
   if(mode==1)current=order[col];
   if(current<0||current>=n||chosen[current])throw std::runtime_error("invalid or duplicate anchor");
   anchors[col]=current;chosen[current]=true;
   std::fill(dist.begin(),dist.end(),-1);dist[current]=0;queue[0]=current;
   int64_t head=0,tail=1;
   while(head<tail&&tail<n){
    int64_t u=queue[head++];
    for(int64_t k=ptr[u];k<ptr[u+1];++k){
     int64_t v=ix[k];
     if(dist[v]<0){dist[v]=dist[u]+1;queue[tail++]=v;if(tail==n)break;}
    }
   }
   if(tail!=n)throw std::runtime_error("disconnected graph");
   for(int64_t v=0;v<n;++v){hops[col*n+v]=dist[v];nearest[v]=std::min(nearest[v],dist[v]);}
   if(mode!=1&&col+1<m){
    int32_t best=-1;
    for(int64_t v:order)if(!chosen[v]&&nearest[v]>best){best=nearest[v];current=v;}
    if(mode==2){
     int32_t retreat=best/2;
     for(int32_t step=0;step<retreat;++step){
      int64_t next=-1;
      for(int64_t k=ptr[current];k<ptr[current+1];++k){
       int64_t v=ix[k];
       if(nearest[v]==nearest[current]-1&&(next<0||rank[v]<rank[next]))next=v;
      }
      if(next<0)throw std::runtime_error("missing shortest-path step");
      current=next;
     }
    }
   }
  }
  std::ofstream out(argv[2],std::ios::binary);
  out.write(reinterpret_cast<char*>(anchors.data()),anchors.size()*8);
  out.write(reinterpret_cast<char*>(hops.data()),hops.size()*4);
  if(!out)throw std::runtime_error("output failed");
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
 return 0;
}
