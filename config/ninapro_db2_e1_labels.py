NINAPRO_DB2_E1_LABELS = {
    1: "Thumb up",
    2: "Index and middle extended, others flexed",
    3: "Ring and little flexed, others extended",
    4: "Thumb opposing base of little finger",
    5: "Abduction of all fingers",
    6: "Fist",
    7: "Pointing index",
    8: "Adduction of extended fingers",
    9: "Wrist supination (middle finger axis)",
    10: "Wrist pronation (middle finger axis)",
    11: "Wrist supination (little finger axis)",
    12: "Wrist pronation (little finger axis)",
    13: "Wrist flexion",
    14: "Wrist extension",
    15: "Wrist radial deviation",
    16: "Wrist ulnar deviation",
    17: "Wrist extension with closed hand",
}

def class_idx_to_name(class_idx: int) -> str:
    assert 0 <= class_idx <= 16, f"Expected class_idx in 0..16, got {class_idx}"
    return NINAPRO_DB2_E1_LABELS[class_idx + 1]
