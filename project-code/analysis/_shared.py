"""Shared constants and utilities for the analysis package."""
import numpy as np

ATTRIBUTION_METHODS = {'SHAP', 'KernelSHAP', 'MedianSHAP', 'LIME', 'LIMEL1',
                       'IntegratedGradients', 'DeepLIFT',
                       'FeaturePermutation', 'FeatureTimePermutation'}
COUNTERFACTUAL_METHODS = {'CoMTE', 'DiCE', 'TSEvo'}
RULE_METHODS = {'Anchors', 'LORESA'}


def get_method_type(method_name):
    if method_name in ATTRIBUTION_METHODS:
        return 'at'
    if method_name in COUNTERFACTUAL_METHODS:
        return 'cf'
    if method_name in RULE_METHODS:
        return 'rb'
    return 'at'


def build_flat_lookup(n_timepoints, n_features, feature_names):
    """Map 'featurename_t' -> flat column index."""
    lookup = {}
    for t in range(n_timepoints):
        for f_idx, fname in enumerate(feature_names):
            lookup[f"{fname.lower().replace(' ', '_')}_{t}"] = t * n_features + f_idx
    return lookup


def build_flat_lookup_2d(n_timepoints, feature_names):
    """Map 'featurename_t' -> (t, f_idx) tuple. Used by reconstruct_rule_masks."""
    lookup = {}
    for t in range(n_timepoints):
        for f_idx, fname in enumerate(feature_names):
            lookup[f"{fname.lower().replace(' ', '_')}_{t}"] = (t, f_idx)
    return lookup


def summarize_values(values):
    """Return {'mean': ..., 'std': ..., 'values': ...} from a list of floats."""
    arr = np.array(values)
    return {'mean': float(arr.mean()), 'std': float(arr.std()), 'values': values}


# Hardcoded master instance sets per dataset.
# These are the canonical instances used for all metric computations.
MASTER_INSTANCES = {
    'ihm': {(730, None), (197, None), (1762, None), (2235, None), (1522, None), (2772, None), (2490, None), (1315, None), (782, None), (586, None), (2030, None), (2151, None), (1484, None), (1222, None), (669, None), (2681, None), (1224, None), (2815, None), (2214, None), (1545, None), (233, None), (1450, None), (2775, None), (2086, None), (539, None), (895, None), (2462, None), (327, None), (2686, None), (2118, None), (399, None), (1920, None), (518, None), (969, None), (201, None), (2265, None), (1563, None), (401, None), (931, None), (1776, None), (997, None), (559, None), (1052, None), (1076, None), (1580, None), (484, None), (695, None), (1593, None), (532, None), (125, None), (2482, None), (763, None), (2739, None), (1610, None), (1678, None), (1055, None), (1121, None), (36, None), (102, None), (2948, None), (2853, None), (2536, None), (1385, None), (1200, None), (2395, None), (1651, None), (1389, None), (1272, None), (147, None), (2610, None), (1908, None), (2742, None), (2042, None), (2931, None), (2559, None), (1857, None), (2319, None), (239, None), (1062, None), (1608, None), (468, None), (1674, None), (1742, None), (1370, None), (56, None), (45, None), (166, None), (311, None), (2032, None), (1464, None), (500, None), (764, None), (2817, None), (1598, None), (2632, None), (1492, None), (1032, None), (1921, None), (2372, None), (860, None)},
    'los': {(2966, None), (1905, None), (2953, None), (3787, None), (3842, None), (3987, None), (2902, None), (1973, None), (1667, None), (2149, None), (1405, None), (1898, None), (1592, None), (3753, None), (2217, None), (2307, None), (1990, None), (82, None), (2945, None), (1805, None), (799, None), (918, None), (3013, None), (33, None), (2073, None), (761, None), (1624, None), (3587, None), (3041, None), (2713, None), (3175, None), (2462, None), (3952, None), (4007, None), (2550, None), (4262, None), (2816, None), (3626, None), (2609, None), (712, None), (1548, None), (3020, None), (40, None), (3656, None), (2967, None), (3779, None), (3112, None), (625, None), (3988, None), (2903, None), (2808, None), (2150, None), (1888, None), (1637, None), (3263, None), (2563, None), (2935, None), (338, None), (2378, None), (844, None), (910, None), (276, None), (3903, None), (1878, None), (1389, None), (1138, None), (4246, None), (3216, None), (3678, None), (1629, None), (568, None), (1323, None), (1895, None), (4384, None), (3565, None), (2797, None), (717, None), (862, None), (545, None), (2519, None), (1344, None), (3668, None), (1949, None), (547, None), (3421, None), (4418, None), (1766, None), (892, None), (564, None), (1002, None), (1202, None), (4008, None), (3757, None), (647, None), (1492, None), (341, None), (792, None), (4393, None), (2936, None), (3640, None)},
    'physionet': {(3932, None), (2385, None), (4108, None), (9311, None), (8195, None), (1667, None), (8767, None), (571, None), (4306, None), (5217, None), (4132, None), (7378, None), (839, None), (6821, None), (6414, None), (6504, None), (7393, None), (5091, None), (152, None), (7512, None), (3625, None), (1345, None), (8491, None), (5436, None), (3277, None), (4210, None), (1373, None), (1441, None), (5198, None), (4575, None), (4885, None), (9344, None), (6366, None), (740, None), (9267, None), (5309, None), (9227, None), (7653, None), (7017, None), (2135, None), (6462, None), (6121, None), (4147, None), (3539, None), (4428, None), (6400, None), (8251, None), (2150, None), (8561, None), (9155, None), (948, None), (6853, None), (8442, None), (1320, None), (6745, None), (7196, None), (2880, None), (2946, None), (7581, None), (1031, None), (6641, None), (3967, None), (6524, None), (3386, None), (7717, None), (2474, None), (7532, None), (4105, None), (5029, None), (3548, None), (9147, None), (5720, None), (8066, None), (4756, None), (3655, None), (1947, None), (1078, None), (1089, None), (6175, None), (32, None), (3261, None), (2015, None), (9047, None), (7779, None), (5937, None), (7301, None), (4880, None), (2710, None), (6284, None), (6295, None), (62, None), (5254, None), (6099, None), (3436, None), (2723, None), (4219, None), (8588, None), (1281, None), (713, None), (768, None), (7045, None), (101, None), (541, None), (8766, None), (2183, None), (1188, None), (2011, None), (3217, None)},
    'seqlbl': {(1012, 100), (1012, 164), (1298, 204), (2393, 245), (2399, 258), (1011, 248), (2402, 165), (2761, 92), (2760, 276), (2760, 230), (2951, 252), (2393, 211), (2358, 122), (2399, 251), (2399, 260), (2399, 205), (2358, 88), (2866, 259), (2356, 99), (1714, 278), (1297, 255), (2761, 178), (3005, 239), (2671, 241), (2358, 138), (2357, 267), (2359, 66), (2673, 122), (2399, 248), (1012, 175), (2394, 270), (2358, 195), (2358, 85), (146, 152), (2762, 293), (2399, 250), (2355, 247), (2382, 298), (1298, 199), (2671, 236), (2886, 246), (2394, 272), (1298, 153), (2760, 268), (2359, 43), (693, 104), (3005, 181), (1012, 170), (1298, 201), (2393, 123), (2763, 257), (2866, 187), (2359, 109), (3005, 211), (2357, 175), (2752, 122), (2762, 187), (2561, 136), (2763, 195), (1297, 247), (2761, 88), (1714, 279), (1592, 219), (2358, 265), (1715, 198), (2393, 262), (2763, 225), (2760, 293), (2357, 287), (2763, 289), (2761, 118), (2760, 183), (2866, 219), (2539, 108), (2358, 130), (206, 135), (2764, 107), (2355, 271), (2763, 26), (1914, 183), (1533, 202), (1012, 103), (2358, 178), (2394, 207), (2341, 210), (2759, 296), (2866, 193), (1914, 158), (1012, 105), (1298, 200), (2672, 266), (2764, 166), (146, 192), (2751, 214), (2866, 88), (2388, 299), (1297, 283), (2273, 77), (2762, 189), (2763, 142), (2760, 219), (2399, 283)},
    'seqreg': {(2693, 28), (1157, 131), (1871, 75), (1157, 140), (2708, 64), (2603, 118), (352, 35), (1927, 146), (416, 56), (79, 53), (79, 117), (2700, 26), (293, 49), (1547, 101), (1225, 50), (1157, 62), (293, 88), (2624, 115), (293, 42), (2700, 37), (332, 64), (1275, 99), (2700, 110), (1446, 118), (695, 134), (695, 143), (79, 149), (1446, 29), (293, 44), (1275, 92), (1032, 48), (89, 104), (293, 129), (293, 147), (1032, 78), (1157, 11), (1157, 139), (79, 62), (1275, 94), (1275, 103), (416, 83), (293, 3), (293, 122), (1032, 62), (1032, 71), (1157, 123), (192, 149), (293, 149), (701, 17), (1257, 70), (1446, 97), (79, 64), (79, 73), (293, 142), (1571, 39), (1940, 141), (2091, 8), (1397, 131), (1275, 25), (1446, 117), (1742, 116), (1547, 93), (2508, 33), (2700, 75), (293, 89), (1160, 59), (2624, 119), (79, 132), (2508, 63), (2700, 4), (192, 146), (1032, 77), (708, 101), (1571, 36), (2698, 27), (1547, 109), (416, 84), (416, 29), (1940, 113), (1032, 54), (1446, 7), (695, 23), (189, 32), (2700, 81), (787, 60), (293, 107), (416, 141), (416, 86), (1446, 119), (2603, 114), (695, 25), (418, 98), (2700, 129), (1940, 142), (79, 40), (701, 148), (293, 109), (2700, 40), (88, 143), (1275, 47)},
}
