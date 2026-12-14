## Valid mapping ratio (%), mean +- sd over 20 seeds

| method    |   ('mean', 'bert_ffn') |   ('mean', 'resnet50_conv') |   ('std', 'bert_ffn') |   ('std', 'resnet50_conv') |
|:----------|-----------------------:|----------------------------:|----------------------:|---------------------------:|
| blind_cbo |                   50.8 |                        55.2 |                  10.1 |                        5.9 |
| cbo       |                   56.9 |                        66.8 |                   8.9 |                        4.1 |
| diag_cbo  |                   60.5 |                        66.6 |                   4.7 |                        3.7 |
| diag_only |                   16.2 |                        26   |                   4.5 |                        6.7 |
| random    |                   14.3 |                        24   |                   5.1 |                        5.4 |
| std_bo    |                   61.9 |                        68.4 |                  11.1 |                        6   |

## Best valid EDP, median (IQR), uJ*cycles

| method    | bert_ffn                     | resnet50_conv                |
|:----------|:-----------------------------|:-----------------------------|
| blind_cbo | 4.85e+10 (2.4e+10-7.87e+10)  | 2.58e+08 (1.52e+08-6.63e+08) |
| cbo       | 5.3e+10 (4.31e+10-1.09e+11)  | 4e+08 (3.16e+08-5.31e+08)    |
| diag_cbo  | 3.84e+10 (1.96e+10-7.49e+10) | 3.45e+08 (2.72e+08-5.61e+08) |
| diag_only | 8.75e+10 (3.23e+10-4.34e+11) | 3.83e+08 (2.81e+08-8.6e+08)  |
| random    | 1.32e+11 (5.27e+10-3.94e+11) | 5.9e+08 (3.28e+08-1.12e+09)  |
| std_bo    | 5.75e+10 (3.51e+10-9.99e+10) | 3.59e+08 (2.71e+08-5.09e+08) |

## Repair success (valid / attempts)

|                                |   sum |   count |   pct |
|:-------------------------------|------:|--------:|------:|
| ('blind_cbo', 'bert_ffn')      |    11 |     336 |   3.3 |
| ('blind_cbo', 'resnet50_conv') |    18 |     331 |   5.4 |
| ('diag_cbo', 'bert_ffn')       |    56 |     304 |  18.4 |
| ('diag_cbo', 'resnet50_conv')  |    74 |     271 |  27.3 |
| ('diag_only', 'bert_ffn')      |   164 |     951 |  17.2 |
| ('diag_only', 'resnet50_conv') |   216 |     830 |  26   |

### multi-violation attempts

|                                |   sum |   count |
|:-------------------------------|------:|--------:|
| ('blind_cbo', 'bert_ffn')      |     0 |     154 |
| ('blind_cbo', 'resnet50_conv') |     0 |     131 |
| ('diag_cbo', 'bert_ffn')       |     7 |      73 |
| ('diag_cbo', 'resnet50_conv')  |     8 |      52 |
| ('diag_only', 'bert_ffn')      |    11 |     206 |
| ('diag_only', 'resnet50_conv') |    18 |     160 |

### single-violation attempts

|                                |   sum |   count |
|:-------------------------------|------:|--------:|
| ('blind_cbo', 'bert_ffn')      |    11 |     182 |
| ('blind_cbo', 'resnet50_conv') |    18 |     200 |
| ('diag_cbo', 'bert_ffn')       |    49 |     231 |
| ('diag_cbo', 'resnet50_conv')  |    66 |     219 |
| ('diag_only', 'bert_ffn')      |   153 |     745 |
| ('diag_only', 'resnet50_conv') |   198 |     670 |

## Wilcoxon (proposed vs other), Holm over 5

| workload      | metric   | vs        |   median_diff |   p_raw |   p_holm |
|:--------------|:---------|:----------|--------------:|--------:|---------:|
| resnet50_conv | vmr      | random    |  42.5         |  0.0001 |   0.0004 |
| resnet50_conv | vmr      | std_bo    |  -2.5         |  0.2327 |   0.4654 |
| resnet50_conv | vmr      | cbo       |   0           |  0.7211 |   0.7211 |
| resnet50_conv | vmr      | blind_cbo |  10           |  0.0001 |   0.0004 |
| resnet50_conv | vmr      | diag_only |  40           |  0.0001 |   0.0004 |
| resnet50_conv | best     | random    |  -1.81094e+08 |  0.0079 |   0.0395 |
| resnet50_conv | best     | std_bo    |  -4.38824e+07 |  0.7562 |   1      |
| resnet50_conv | best     | cbo       |  -4.35028e+07 |  0.498  |   1      |
| resnet50_conv | best     | blind_cbo |   5.04597e+07 |  0.8408 |   1      |
| resnet50_conv | best     | diag_only |  -3.28988e+07 |  0.0557 |   0.2229 |
| bert_ffn      | vmr      | random    |  46.6667      |  0.0001 |   0.0004 |
| bert_ffn      | vmr      | std_bo    |  -5           |  0.1585 |   0.2543 |
| bert_ffn      | vmr      | cbo       |   3.3333      |  0.1271 |   0.2543 |
| bert_ffn      | vmr      | blind_cbo |   8.3333      |  0.0003 |   0.001  |
| bert_ffn      | vmr      | diag_only |  45           |  0.0001 |   0.0004 |
| bert_ffn      | best     | random    |  -6.78919e+10 |  0.0003 |   0.0016 |
| bert_ffn      | best     | std_bo    |  -1.45914e+10 |  0.498  |   0.996  |
| bert_ffn      | best     | cbo       |  -1.17183e+09 |  0.2774 |   0.8321 |
| bert_ffn      | best     | blind_cbo |  -8.95528e+09 |  0.5706 |   0.996  |
| bert_ffn      | best     | diag_only |  -6.59241e+10 |  0.0012 |   0.0048 |

## Median best EDP / exact optimum

|           |   resnet50_conv |   bert_ffn |
|:----------|----------------:|-----------:|
| random    |            15.4 |       40.3 |
| std_bo    |             9.4 |       17.5 |
| cbo       |            10.4 |       16.2 |
| blind_cbo |             6.7 |       14.8 |
| diag_cbo  |             9   |       11.7 |
| diag_only |            10   |       26.6 |

Runs without any valid design: 0
