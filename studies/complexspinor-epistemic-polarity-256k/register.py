import time,json
from pathlib import Path
from storage import filehash
p=Path('../prior_span_confidence_256k')
q=Path('../prior_precast_pareto_64k')
a=json.loads((p/'PREREGISTRATION.json').read_bytes())
d={k:a[k] for k in ['banks','seeds','cores','distances','batches','expected_corpus','short_sha256','nl','inputs','router','guard_sha256']}
d.update(study='COMPLEXSPINOR_EPISTEMIC_POLARITY_256K',registered_ns=time.time_ns(),brief=filehash('REGISTERED_BRIEF.md'),
 manifests={x.name:filehash(x/'SHA256SUMS') for x in (p,q)},clauses=filehash('clauses.py'),baseline=json.loads((p/'LOCK.json').read_bytes())['settings'],
 splits='Exact templates, cue assignments, names, rates and poison intervention committed in clauses.py. 320 train, 160 validation, 96 strict OOD per frame, across three fixed models. ID diagnostic reuses training frames only on unseen names, sentences and reserved prose, 64/frame after lock. No test prompt generation or scoring before lock. Corpus-only hashing for exclusion before development. Remove the 4+1 overlapping sentences from development, never change inherited test. Remove reserved markers from development filler. Strict disjoint marked cue tokens, full frames, names, sentences and prompt hashes. Ordinary grammar words and relation labels shared. Track legacy test separately.',
 features='640 FP32. Coordinate mean and max over all 256 detrended hidden coordinates, from byte after prior terminator through final terminator inclusive. Append mean and max over retained words of normalized 24D projection then 40D refinement, including untagged words. Native event writes only subject to residual filter. Reads unchanged. EPIGATE FIFO32 and EPIGATE-SPAN S5 priority with unchanged hit rule. No lexical inputs. Report table separately from accumulator and detector.',
 fit='Per seed CPU FP32 single thread. Train-only standardization, std floor .0001, fold into first affine. All terminal sentences. Balanced binary BCE (plain, contrast, update positive). AdamW lr .003 decay .01 full batch 120 epochs, check every 5, earliest lowest balanced validation BCE. Linear first and SiLU 24 hidden, seed+44000 and +44001. Per seed choose highest validation AUROC (linear tie). Inclusive logit threshold min of lowest plain and 5th percentile contrast (sorted index floor(.05n)) minus .25. No post-lock tuning.',
 arms=['A-precast','C-precast','FIFO-32','SPANCONF-32','EPIGATE-SPAN-32'],
 g1='All three seeds. Report intrinsic AUROC on all terminal sentences and native-conditioned FPR/TPR, any emitted write and operand-exact rates. Transparent train-only negative keyword veto on native. FIFO128 also. Criterion per seed OOD AUROC >=.80, native conditional FPR <=.15, plain and contrast conditional recall >=.90 separately. Report by cue, no dropping unextractable forms.',
 long=dict(lengths=a['long']['lengths'],tasks=a['long']['tasks'],pairs=a['long']['pairs'],seed_offset=580000,slab=4096,
 protocol='All clean parent streams. Poison at 16,64,128,256K using clauses.poison on all six tasks. Three late negation, hypothetical, quoted decoys on first hop. Shared prefix up to last slab. Carry cache. Native and vetoed events can be replayed across policies. Same seven greedy byte target prefix metric. Multi = query depth >=2. Report all and multi. Corrections and retractions 96 per OOD update/retraction frame and ordinary overwrite per seed, explicit match-current delete diagnostic separate from learned veto.'),
 serving='parent release 8191+32 same rotation, warm >=1.1s and synchronized active >=1s. CUPTI separate single cached byte. Pool tokens over seconds, joules, max allocator peak. Independent PyTorch bulk and scalar stdlib from captured activations, priority replay and greedy checks.',
 gates=dict(G0='Zero split leakage and frozen 2240256/19270 plus event unchanged. Checksums before/after.',
 G1='See g1. Also compare keyword veto.',G2='Clean >=.92 separately 64/128/256K pooled, poisoned >=.85 (target .90) pooled all and multi at every poisoned length.',
 G3='Zero lost vs archived NL5 among 11520. Both overlapping grids G2 10, G5 22, suffix 240 each.',archive_G2=a['gates']['archive_G2'],archive_G5=a['gates']['archive_G5'],
 G4='0 discrete parity errors. Strict speed, energy efficiency, allocator peak simultaneous wins over A in 15/15 and pooled 5/5 for EPIGATE-SPAN.',
 G5='Serial guard, expandable segments, .73, zero allocated, post <=5MiB. Pure stdlib R4 x3 both scripts. >=100 kills no survivors, no bare asserts.'))
with open('PREREGISTRATION.json','x') as f:json.dump(d,f,sort_keys=True,indent=2);f.write('\n')
with open('PREREGISTRATION.sha256','x') as f:f.write(filehash('PREREGISTRATION.json')+'  PREREGISTRATION.json\n')
for k in ('json','sha256'):Path('PREREGISTRATION.'+k).chmod(0o444)
