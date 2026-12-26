# REV3 depth tables (fingerprint 9c4372fee8d7)


## physionet  (conformal width: width_hcp)

| arm | seeds | MAE | Dg AUSE | Dg Spearman | width@90 | params | fwd s |
|---|---|---|---|---|---|---|---|
| A0 | 5 | 0.318$\pm$0.008 | 0.396$\pm$0.016 | 0.302$\pm$0.020 | 1.26$\pm$0.03 | -- | -- |
| A1 | 5 | 0.304$\pm$0.008 | 0.394$\pm$0.014 | 0.300$\pm$0.015 | 1.20$\pm$0.02 | 693041$\pm$0 | 0.56$\pm$0.19 |
| A2 | 5 | 0.310$\pm$0.006 | 0.387$\pm$0.005 | 0.306$\pm$0.008 | 1.23$\pm$0.03 | 692009$\pm$0 | 0.39$\pm$0.14 |
| C0 | 5 | 0.302$\pm$0.012 | 0.355$\pm$0.006 | 0.345$\pm$0.011 | 1.16$\pm$0.05 | -- | -- |
| C1 | 5 | 0.294$\pm$0.004 | 0.362$\pm$0.006 | 0.335$\pm$0.015 | 1.14$\pm$0.03 | 690977$\pm$0 | 0.78$\pm$0.32 |
| K5 | 5 | 0.315$\pm$0.007 | 0.356$\pm$0.004 | 0.353$\pm$0.010 | 1.20$\pm$0.03 | 691493$\pm$0 | 0.37$\pm$0.13 |

### K1 accuracy (MAE ratios, per seed)

- MAE(A1)/MAE(A0) = 0.9556 (per seed ['0.967', '0.929', '0.963', '0.959', '0.960'])
- MAE(A2)/MAE(A0) = 0.9772 (per seed ['0.996', '0.961', '0.978', '0.985', '0.967'])
- MAE(A1)/MAE(C1) = 1.0330 (per seed ['1.008', '1.031', '1.057', '1.027', '1.043'])
- MAE(C1)/MAE(C0) = 0.9743 (per seed ['1.016', '0.985', '0.968', '0.936', '0.967'])
- MAE(K5)/MAE(A0) = 0.9902 (per seed ['0.997', '0.983', '0.989', '0.992', '0.990'])

### K2 decode-layer D_g under depth

- A1 vs A0: ΔAUSE -0.0024 (A1 behind in 1/5), width ratio 0.951 (wider in 0/5) → RESULTS DO NOT CHANGE
- A2 vs A0: ΔAUSE -0.0095 (A2 behind in 1/5), width ratio 0.969 (wider in 0/5) → RESULTS DO NOT CHANGE
- A1 vs C1 (matched): ΔAUSE +0.0319 (A1 ahead 0/5), width ratio 1.057 (A1 narrower 0/5)

### K3 encoder-layer read-outs (carried to the query) vs the decode D_g, same model


**A1** (decode D_g AUSE 0.394$\pm$0.014)

| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |
|---|---|---|---|
| enc0_U | 0.600$\pm$0.030 | 0.070$\pm$0.020 | 5/5 |
| enc0_U_noself | 0.600$\pm$0.030 | 0.070$\pm$0.019 | 5/5 |
| enc0_sigma | 0.527$\pm$0.026 | 0.123$\pm$0.027 | 5/5 |
| enc0_trSigmaV | 0.513$\pm$0.004 | 0.143$\pm$0.007 | 5/5 |
| enc1_U | 0.647$\pm$0.037 | 0.038$\pm$0.023 | 5/5 |
| enc1_U_noself | 0.647$\pm$0.037 | 0.038$\pm$0.023 | 5/5 |
| enc1_sigma | 0.536$\pm$0.028 | 0.124$\pm$0.022 | 5/5 |
| enc1_trSigmaV | 0.502$\pm$0.009 | 0.162$\pm$0.007 | 5/5 |
| enc2_U | 0.650$\pm$0.015 | 0.030$\pm$0.010 | 5/5 |
| enc2_U_noself | 0.652$\pm$0.015 | 0.029$\pm$0.010 | 5/5 |
| enc2_sigma | 0.524$\pm$0.024 | 0.130$\pm$0.022 | 5/5 |
| enc2_trSigmaV | 0.495$\pm$0.009 | 0.174$\pm$0.011 | 5/5 |

extended scale (self) relative weights: Dg 0.949, U 0.048, enc0_U 0.003, enc1_U 0.000, enc2_U 0.000

extended scale (noself) relative weights: Dg 0.950, U 0.042, enc0_U_noself 0.008, enc1_U_noself 0.000, enc2_U_noself 0.000

P3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): True

**A2** (decode D_g AUSE 0.387$\pm$0.005)

| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |
|---|---|---|---|
| enc2_U | 0.644$\pm$0.017 | 0.033$\pm$0.013 | 5/5 |
| enc2_U_noself | 0.646$\pm$0.017 | 0.033$\pm$0.012 | 5/5 |
| enc2_sigma | 0.531$\pm$0.010 | 0.125$\pm$0.014 | 5/5 |
| enc2_trSigmaV | 0.489$\pm$0.015 | 0.173$\pm$0.020 | 5/5 |

extended scale (self) relative weights: Dg 0.973, U 0.027, enc2_U 0.000

extended scale (noself) relative weights: Dg 0.973, U 0.027, enc2_U_noself 0.000

P3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): True

**C1** (decode D_g AUSE 0.362$\pm$0.006)

| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |
|---|---|---|---|
| enc0_U | 0.612$\pm$0.019 | 0.058$\pm$0.015 | 5/5 |
| enc0_U_noself | 0.612$\pm$0.019 | 0.058$\pm$0.015 | 5/5 |
| enc0_vdisp | 0.563$\pm$0.050 | 0.090$\pm$0.042 | 5/5 |
| enc1_U | 0.641$\pm$0.033 | 0.041$\pm$0.019 | 5/5 |
| enc1_U_noself | 0.641$\pm$0.033 | 0.041$\pm$0.019 | 5/5 |
| enc1_vdisp | 0.511$\pm$0.013 | 0.142$\pm$0.018 | 5/5 |
| enc2_U | 0.649$\pm$0.020 | 0.035$\pm$0.021 | 5/5 |
| enc2_U_noself | 0.650$\pm$0.020 | 0.035$\pm$0.020 | 5/5 |
| enc2_vdisp | 0.514$\pm$0.018 | 0.139$\pm$0.021 | 5/5 |

extended scale (self) relative weights: Dg 0.919, partition 0.062, enc0_U 0.000, enc1_U 0.000, enc2_U 0.019

extended scale (noself) relative weights: Dg 0.918, partition 0.062, enc0_U_noself 0.000, enc1_U_noself 0.000, enc2_U_noself 0.020

P3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): True

### K4 thinning ratio Λ^R/(πΛ) per layer (mean over queries and seeds)


**A1**

| layer/mode | π=0.9 | π=0.7 | π=0.5 | π=0.3 |
|---|---|---|---|---|
| enc0/reenc | 1.0047 | 1.0160 | 1.0387 | 1.0924 |
| enc0/reenc_noself | 1.0003 | 0.9991 | 0.9993 | 1.0006 |
| enc0/frozen | 1.0047 | 1.0160 | 1.0387 | 1.0924 |
| enc0/frozen_noself | 1.0003 | 0.9991 | 0.9993 | 1.0006 |
| enc1/reenc | 1.0059 | 1.0208 | 1.0500 | 1.1192 |
| enc1/reenc_noself | 0.9998 | 0.9971 | 0.9949 | 0.9915 |
| enc1/frozen | 1.0064 | 1.0228 | 1.0545 | 1.1298 |
| enc1/frozen_noself | 1.0003 | 0.9990 | 0.9991 | 1.0008 |
| enc2/reenc | 1.0079 | 1.0286 | 1.0678 | 1.1606 |
| enc2/reenc_noself | 0.9996 | 0.9965 | 0.9932 | 0.9880 |
| enc2/frozen | 1.0086 | 1.0312 | 1.0741 | 1.1754 |
| enc2/frozen_noself | 1.0003 | 0.9990 | 0.9991 | 1.0006 |
| dec/reenc | 1.0000 | 0.9981 | 0.9966 | 0.9948 |
| dec/reenc_noself | 1.0000 | 0.9981 | 0.9966 | 0.9948 |
| dec/frozen | 1.0003 | 0.9993 | 0.9994 | 1.0012 |
| dec/frozen_noself | 1.0003 | 0.9993 | 0.9994 | 1.0012 |

**A2**

| layer/mode | π=0.9 | π=0.7 | π=0.5 | π=0.3 |
|---|---|---|---|---|
| enc2/reenc | 1.0082 | 1.0300 | 1.0708 | 1.1672 |
| enc2/reenc_noself | 0.9997 | 0.9971 | 0.9944 | 0.9900 |
| enc2/frozen | 1.0088 | 1.0320 | 1.0758 | 1.1795 |
| enc2/frozen_noself | 1.0003 | 0.9991 | 0.9991 | 1.0006 |
| dec/reenc | 1.0001 | 0.9984 | 0.9972 | 0.9964 |
| dec/reenc_noself | 1.0001 | 0.9984 | 0.9972 | 0.9964 |
| dec/frozen | 1.0004 | 0.9993 | 0.9993 | 1.0012 |
| dec/frozen_noself | 1.0004 | 0.9993 | 0.9993 | 1.0012 |
| A0 dec/reenc (REV1) | 1.0001 | 0.9982 | 0.9970 | 0.9956 |

### K5 dense-regime gap (PhysioNet): D_g AUSE K5 vs A0 vs C0

- gap to C0: A0 +0.0411, K5 +0.0009 (narrows: True; closes: False)

## ushcn  (conformal width: width_hcp)

| arm | seeds | MAE | Dg AUSE | Dg Spearman | width@90 | params | fwd s |
|---|---|---|---|---|---|---|---|
| A0 | 5 | 0.300$\pm$0.017 | 0.256$\pm$0.012 | 0.630$\pm$0.017 | 0.82$\pm$0.05 | -- | -- |
| A1 | 5 | 0.304$\pm$0.018 | 0.263$\pm$0.011 | 0.612$\pm$0.024 | 0.86$\pm$0.07 | 689073$\pm$0 | 0.13$\pm$0.05 |
| A2 | 5 | 0.305$\pm$0.016 | 0.260$\pm$0.014 | 0.620$\pm$0.027 | 0.87$\pm$0.05 | 688041$\pm$0 | 0.12$\pm$0.03 |
| C0 | 5 | 0.303$\pm$0.019 | 0.264$\pm$0.004 | 0.626$\pm$0.016 | 0.91$\pm$0.06 | -- | -- |
| C1 | 5 | 0.302$\pm$0.019 | 0.258$\pm$0.015 | 0.636$\pm$0.010 | 0.92$\pm$0.12 | 687009$\pm$0 | 0.29$\pm$0.10 |

### K1 accuracy (MAE ratios, per seed)

- MAE(A1)/MAE(A0) = 1.0132 (per seed ['1.012', '1.041', '1.014', '0.987', '1.011'])
- MAE(A2)/MAE(A0) = 1.0161 (per seed ['1.009', '1.040', '1.015', '0.999', '1.018'])
- MAE(A1)/MAE(C1) = 1.0094 (per seed ['0.998', '1.014', '1.024', '0.997', '1.015'])
- MAE(C1)/MAE(C0) = 0.9965 (per seed ['0.995', '1.040', '0.981', '0.975', '0.991'])

### K2 decode-layer D_g under depth

- A1 vs A0: ΔAUSE +0.0069 (A1 behind in 4/5), width ratio 1.060 (wider in 4/5) → CHANGED
- A2 vs A0: ΔAUSE +0.0044 (A2 behind in 4/5), width ratio 1.068 (wider in 5/5) → CHANGED
- A1 vs C1 (matched): ΔAUSE +0.0053 (A1 ahead 1/5), width ratio 0.946 (A1 narrower 3/5)

### K3 encoder-layer read-outs (carried to the query) vs the decode D_g, same model


**A1** (decode D_g AUSE 0.263$\pm$0.011)

| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |
|---|---|---|---|
| enc0_U | 0.968$\pm$0.128 | -0.094$\pm$0.127 | 5/5 |
| enc0_U_noself | 0.966$\pm$0.129 | -0.092$\pm$0.127 | 5/5 |
| enc0_sigma | 0.872$\pm$0.120 | -0.038$\pm$0.208 | 5/5 |
| enc0_trSigmaV | 0.645$\pm$0.116 | 0.080$\pm$0.133 | 5/5 |
| enc1_U | 0.983$\pm$0.168 | -0.205$\pm$0.240 | 5/5 |
| enc1_U_noself | 0.983$\pm$0.169 | -0.206$\pm$0.236 | 5/5 |
| enc1_sigma | 0.988$\pm$0.181 | -0.213$\pm$0.141 | 5/5 |
| enc1_trSigmaV | 0.626$\pm$0.113 | 0.163$\pm$0.039 | 5/5 |
| enc2_U | 1.000$\pm$0.156 | -0.157$\pm$0.195 | 5/5 |
| enc2_U_noself | 0.997$\pm$0.156 | -0.152$\pm$0.194 | 5/5 |
| enc2_sigma | 0.783$\pm$0.111 | 0.063$\pm$0.200 | 5/5 |
| enc2_trSigmaV | 0.679$\pm$0.145 | 0.037$\pm$0.130 | 5/5 |

extended scale (self) relative weights: Dg 0.802, U 0.198, enc0_U 0.000, enc1_U 0.000, enc2_U 0.000

extended scale (noself) relative weights: Dg 0.802, U 0.198, enc0_U_noself 0.000, enc1_U_noself 0.000, enc2_U_noself 0.000

P3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): True

**A2** (decode D_g AUSE 0.260$\pm$0.014)

| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |
|---|---|---|---|
| enc2_U | 0.918$\pm$0.166 | -0.155$\pm$0.266 | 5/5 |
| enc2_U_noself | 0.916$\pm$0.167 | -0.153$\pm$0.267 | 5/5 |
| enc2_sigma | 0.849$\pm$0.152 | -0.105$\pm$0.321 | 5/5 |
| enc2_trSigmaV | 0.637$\pm$0.119 | 0.059$\pm$0.188 | 5/5 |

extended scale (self) relative weights: Dg 0.960, U 0.040, enc2_U 0.000

extended scale (noself) relative weights: Dg 0.960, U 0.040, enc2_U_noself 0.000

P3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): True

**C1** (decode D_g AUSE 0.258$\pm$0.015)

| encoder signal | AUSE | Spearman | behind decode D_g (seeds) |
|---|---|---|---|
| enc0_U | 0.966$\pm$0.206 | -0.158$\pm$0.208 | 5/5 |
| enc0_U_noself | 0.964$\pm$0.208 | -0.156$\pm$0.207 | 5/5 |
| enc0_vdisp | 0.614$\pm$0.185 | 0.197$\pm$0.235 | 5/5 |
| enc1_U | 1.051$\pm$0.130 | -0.266$\pm$0.141 | 5/5 |
| enc1_U_noself | 1.049$\pm$0.131 | -0.264$\pm$0.143 | 5/5 |
| enc1_vdisp | 0.786$\pm$0.222 | 0.055$\pm$0.199 | 5/5 |
| enc2_U | 0.916$\pm$0.117 | -0.101$\pm$0.236 | 5/5 |
| enc2_U_noself | 0.915$\pm$0.119 | -0.102$\pm$0.237 | 5/5 |
| enc2_vdisp | 0.782$\pm$0.183 | -0.056$\pm$0.191 | 5/5 |

extended scale (self) relative weights: Dg 0.895, partition 0.105, enc0_U 0.000, enc1_U 0.000, enc2_U 0.000

extended scale (noself) relative weights: Dg 0.895, partition 0.105, enc0_U_noself 0.000, enc1_U_noself 0.000, enc2_U_noself 0.000

P3 (every encoder read-out behind the decode read-out in ≥4/5 seeds): True

### K4 thinning ratio Λ^R/(πΛ) per layer (mean over queries and seeds)


**A1**

| layer/mode | π=0.9 | π=0.7 | π=0.5 | π=0.3 |
|---|---|---|---|---|
| enc0/reenc | 1.0010 | 1.0001 | 1.0006 | 1.0075 |
| enc0/reenc_noself | 1.0004 | 0.9978 | 0.9953 | 0.9952 |
| enc0/frozen | 1.0010 | 1.0001 | 1.0006 | 1.0075 |
| enc0/frozen_noself | 1.0004 | 0.9978 | 0.9953 | 0.9952 |
| enc1/reenc | 1.0012 | 1.0012 | 1.0032 | 1.0131 |
| enc1/reenc_noself | 1.0005 | 0.9986 | 0.9970 | 0.9988 |
| enc1/frozen | 1.0013 | 1.0013 | 1.0035 | 1.0131 |
| enc1/frozen_noself | 1.0006 | 0.9987 | 0.9973 | 0.9987 |
| enc2/reenc | 1.0001 | 0.9989 | 0.9993 | 1.0017 |
| enc2/reenc_noself | 0.9997 | 0.9970 | 0.9950 | 0.9917 |
| enc2/frozen | 1.0005 | 1.0002 | 1.0019 | 1.0084 |
| enc2/frozen_noself | 1.0000 | 0.9983 | 0.9976 | 0.9982 |
| dec/reenc | 0.9998 | 0.9976 | 0.9967 | 0.9965 |
| dec/reenc_noself | 0.9998 | 0.9976 | 0.9967 | 0.9965 |
| dec/frozen | 1.0000 | 0.9981 | 0.9984 | 1.0003 |
| dec/frozen_noself | 1.0000 | 0.9981 | 0.9984 | 1.0003 |

**A2**

| layer/mode | π=0.9 | π=0.7 | π=0.5 | π=0.3 |
|---|---|---|---|---|
| enc2/reenc | 1.0003 | 0.9998 | 1.0001 | 1.0034 |
| enc2/reenc_noself | 0.9997 | 0.9977 | 0.9952 | 0.9922 |
| enc2/frozen | 1.0004 | 1.0005 | 1.0011 | 1.0073 |
| enc2/frozen_noself | 0.9999 | 0.9985 | 0.9963 | 0.9960 |
| dec/reenc | 0.9997 | 0.9974 | 0.9967 | 0.9971 |
| dec/reenc_noself | 0.9997 | 0.9974 | 0.9967 | 0.9971 |
| dec/frozen | 0.9998 | 0.9981 | 0.9982 | 1.0004 |
| dec/frozen_noself | 0.9998 | 0.9981 | 0.9982 | 1.0004 |
| A0 dec/reenc (REV1) | 0.9996 | 0.9976 | 0.9971 | 0.9978 |
