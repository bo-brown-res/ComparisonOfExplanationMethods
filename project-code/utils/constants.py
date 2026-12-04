import numpy as np

FLOAT_TOLERANCE = 0.0000000001

MIMIC3_DEFAULTINITIALVALUES = np.array([
    0.0, 
    59.0, 
    0.21, 
    4, 
    6, 
    15, 
    5, 
    128, 
    86, 
    170.0,
    77.0, 
    98.0, 
    19.0, 
    118.0, 
    36.6, 
    81.0, 
    7.4])

# Clinically plausible ranges (min, max) per feature. Values outside are replaced with NaN.
# Column names are lowercased for matching.
MIMIC3_VALID_RANGES = {
    'capillary refill rate':                (0, 1),
    'diastolic blood pressure':             (0, 375),
    'fraction inspired oxygen':             (0, 1.0),
    'glascow coma scale eye opening':       (1, 4),
    'glascow coma scale motor response':    (1, 6),
    'glascow coma scale total':             (3, 15),
    'glascow coma scale verbal response':   (1, 5),
    'glucose':                              (0, 2200),
    'heart rate':                           (0, 390),
    'height':                               (30, 260),
    'mean blood pressure':                  (0, 450),
    'oxygen saturation':                    (0, 100),
    'respiratory rate':                     (0, 100),
    'systolic blood pressure':              (0, 375),
    'temperature':                          (14, 47),
    'weight':                               (0.5, 500),
    'ph':                                   (6.0, 9.0),
}

MIMIC3COLMAPS ={
    'Glasgow coma scale eye opening': {
        'response': 1,
        '1': 1,
        'pain': 2,
        '2': 2,
        'speech': 3,
        '3': 3,
        'spontaneously': 4,
        '4': 4,
        'nan': np.nan,
    },
    'Glasgow coma scale motor response': {
        '1': 1,
        '2': 2,
        '3': 3,
        '4': 4,
        '5': 5,
        '6': 6,
        'flexion': 3,
        'extension': 2,
        'withdraws': 4,
        'pain': 5,
        'response': 1,
        'commands': 6,
        'nan': np.nan
    },
    'Glasgow coma scale verbal response': {
        '1': 1,
        '2': 2,
        '3': 3,
        '4': 4,
        '5': 5,
        'confused': 4,
        'inappropriate': 3,
        'incomprehensible': 2,
        'response': 1,
        'oriented': 5,
        'nan': np.nan,
    }
}

CALCULATE_N_CATEGORIES = 'calculate'