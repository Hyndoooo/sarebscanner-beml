
def get_selected_feature_names(feature_names, selected_mask):
    selected = [
        name
        for name, is_selected in zip(feature_names, selected_mask)
        if is_selected
    ]

    if not selected:
        raise ValueError("PSO tidak memilih fitur apa pun.")

    return selected
