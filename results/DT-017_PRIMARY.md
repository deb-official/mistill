# DT-017 primary teacher cross-fit

Two folds of 47 patients / 50 traces each; rank on one fold and measure on the other with fold-local, patient-disjoint
donors and fresh controls for every displayed ranking. Values are per-patient medians except global knock-in, which also
has patient-bootstrap intervals. `replicates` and `preserved` follow the locked reading. No note identifiers are included.

| Decision | k | necessity | knock-in [patient 95%] | layer-random 0 | layer-random 1 | random 0 | random 1 | bottom | replicates / preserved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| chapter | 8 | +0.455 | +0.341 [+0.324, +0.367] | 0.004 | 0.007 | 0.002 | 0.001 | 0.382 | yes |
| chapter | 40 | +0.953 | +0.578 [+0.555, +0.612] | 0.009 | -0.005 | 0.030 | 0.029 | 0.513 | yes |
| character | 8 | +0.498 | +0.464 [+0.455, +0.477] | -0.001 | -0.003 | 0.002 | 0.002 | -0.589 | yes |
| character | 40 | +0.986 | +0.729 [+0.723, +0.753] | -0.083 | -0.066 | 0.023 | 0.016 | -0.752 | yes |
| contrastive | 8 | +0.499 | +0.696 [+0.635, +0.707] | -0.005 | -0.000 | 0.001 | 0.003 | -0.513 | yes |
| contrastive | 40 | +0.734 | +0.829 [+0.798, +0.865] | -0.041 | -0.004 | 0.005 | 0.020 | -0.690 | yes |

Every kind/k cell replicates with effect size preserved within the pre-registered 0.10 band. The selected sets beat both
layer-matched draws on the pooled patient sign test in every cell. Necessity is the 1-nat floored median; knock-in is the
normalized recovery median with patient-bootstrap intervals.
