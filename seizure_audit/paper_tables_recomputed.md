## sweep dir: models in filt_default: ['cnn1d', 'knn', 'rf', 'svm', 'trivial_ll'] folds 20
## seven dir models: ['neurotrans', 'setcn_bigru', 'tcn_bigru'] rows 180

### sweep filt_default (mean over folds of seed means, %), std of BAcc across folds
            bal_acc    f1  sens  spec  prec   std
model                                            
cnn1d          94.5  93.8  92.6  96.3  96.1  10.6
knn            94.9  95.2  95.8  93.9  94.9  10.2
rf             93.9  94.7  96.1  91.7  94.0  13.7
svm            94.5  95.2  96.3  92.7  94.5  12.2
trivial_ll     93.2  93.2  92.9  93.5  93.7  12.7

### sweep rand (mean over folds of seed means, %), std of BAcc across folds
            bal_acc    f1  sens  spec  prec   std
model                                            
cnn1d          83.8  80.7  80.1  87.6  86.9  12.3
knn            84.9  84.9  84.9  84.9  85.7  11.0
rf             86.0  86.6  87.9  84.2  85.9  12.5
svm            85.0  85.4  86.8  83.2  84.8  11.8
trivial_ll     79.8  81.3  86.0  73.5  78.3  11.6

### seven filt_default (mean over folds of seed means, %), std of BAcc across folds
             bal_acc    f1  sens  spec  prec   std
model                                             
neurotrans      94.0  93.6  92.8  95.2  95.2  12.4
setcn_bigru     94.0  93.2  91.9  96.1  95.9  10.9
tcn_bigru       93.6  92.6  91.4  95.9  95.7  10.7

### seven rand (mean over folds of seed means, %), std of BAcc across folds
             bal_acc    f1  sens  spec  prec   std
model                                             
neurotrans      84.1  83.9  84.4  83.8  84.9  11.3
setcn_bigru     81.8  78.8  79.1  84.5  83.9  12.0
tcn_bigru       82.3  79.7  80.2  84.3  84.0  11.4

### folds with seed-mean BAcc==1.0 (filt_default): {'cnn1d': 3, 'knn': 7, 'rf': 7, 'svm': 5, 'trivial_ll': 6}
### folds with BAcc==1.0 (rand): {'cnn1d': 0, 'knn': 0, 'rf': 0, 'svm': 0, 'trivial_ll': 0}

## R1 vs R4 (threshold_val/r4_per_fold.csv) (288, 10) ['rf' 'knn' 'svm' 'cnn1d'] 24 [0, 1, 2]
cnn1d: BAcc 0.723->0.776 d=+0.053 CI[+0.006,+0.092] improved 19/24 FP/h 15.60->14.49 c==6 in 61/72
knn: BAcc 0.705->0.755 d=+0.050 CI[+0.031,+0.072] improved 19/24 FP/h 23.79->14.53 c==6 in 64/72
rf: BAcc 0.722->0.781 d=+0.059 CI[+0.032,+0.089] improved 19/24 FP/h 11.03->14.88 c==6 in 60/72
svm: BAcc 0.721->0.777 d=+0.056 CI[+0.029,+0.086] improved 17/24 FP/h 14.85->15.01 c==6 in 66/72
