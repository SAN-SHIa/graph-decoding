# ALL13 vs GeoAnD(ours): seven datasets, frozen protocol

Authorized 2026-11-10: expand the all-structural-feature study to seven datasets
and compare with GeoAnD(ours). Cora, CiteSeer, PubMed, Photo, Computers, CS,
Physics; seeds0–4. Two methods, EDC and ALL13, 70 new full-budget fits.
No zero-padded arm in this extension. All seven datasets report the same five
seeds. Additionally report seeds0/1/2 for comparison with the published local
seven-dataset table; never mix 3-seed historical SD with 5-seed experimental SD.

Fixed original LCC graphs and split0; original node attributes are excluded.
Reuse historical public citation splits and 20 train/30 val per class for
Amazon/Coauthor. Transductive visible graph; labels never enter the encoder.
500 uniform-without-replacement anchors, original graph-hop log1p/Z-score;
position projection32, 3 GraphSAGE layers, dropout .3, position skip, output8.
Adam .004, 400 final epochs, no weight decay, clipnorm1, edge/nonedge BCE1:1,
positive-edge budget min(50000, number of undirected positive edges), no walk loss.
Only the original fit function is used. Deterministic CUDA runtime and paired
shared weights, graph, split, anchor IDs/positions, pair sampler and dropout RNG.

EDC uses original3 structural fields. ALL13 reuses the 2026-11-09 expanded
encoder without changes: channels E,D,C,H,core,PR,BC64,CLOSE64,CI1,CI2,ST,TRI,CR
enter both the trunk and two gates. +5120 parameters; not equal capacity.
Raw-Z-score descriptors; E retains historical semantics, new metrics use simple
unweighted undirected graph. PR alpha .85; fixed 64-source seed20261020 BC and
Closeness; exact radius1/2 CI and exact Cycle Ratio. No feature selection,
threshold/transform tuning, test-based choices or substitution of failed metrics.
Vendor the audited historical metric implementations with source hashes.
Cycle Ratio enumeration is accelerated without changing its definition: for
each triangle-free root, remove root and enumerate shortest-path DAGs between
neighbor pairs whose distance equals the root's shortest-cycle length minus2.
Canonical cycle deduplication and co-occurrence normalization remain unchanged.
Keep metrics_legacy.cpp as the original reference, and independently validate
the optimized enumeration against brute-force cycles, random graphs and saved
historical raw metrics. No approximation or truncation is introduced.
Cora/PubMed features may reuse verified raw caches; others are freshly computed.
Verify core/triangle/stationary against independent implementations.

Linear probes: train-only StandardScaler; validation accuracy chooses C from
.01,.1,1,10,100, smaller C wins ties. Report tuned validation AND final test
Accuracy/Macro-F1 for both arms. Author probe retained as secondary artifacts.
Models always use final epoch, no test checkpoint selection. Statistics are
5-seed mean/sample SD and same-seed ALL13-minus-EDC differences per dataset;
95% t intervals are exploratory and uncorrected. Macro dataset average separate.
Three-seed subset is directly compared with frozen historical GeoAnD predictions.

Persist graph/feature/source/anchor/split hashes, histories, weights, embeddings,
predictions and full probe plus checkpoint forward replays before atomic commit.
Audit 21 historical GeoAnD predictions/splits and compare fresh seeds0–2 against
them; report any numeric discrepancy, do not replace fresh results silently.
Preflight smoke: seven datasets x two arms x seed0 x two epochs =14 fits.
Formal execution on GPUs0/1, at most one fit process per GPU, one CPU thread.
Failure records remain visible; no incomplete group can be declared complete.
