import os

CLASS_NAMES = {
    "Brain": ["Brain"],
    "Liver": ["Liver"],
    "Retina": ["Retina"],
    "Colon_clinicDB": ["Colon_clinicDB"],
    "Colon_colonDB": ["Colon_colonDB"],
    "Colon_Kvasir": ["Kvasir"],
    "Colon_cvc300": ["CVC-300"],
    "MVTec": [
        "bottle",
        "cable",
        "capsule",
        "carpet",
        "grid",
        "hazelnut",
        "leather",
        "metal_nut",
        "pill",
        "screw",
        "tile",
        "transistor",
        "toothbrush",
        "wood",
        "zipper",
    ],
    "VisA": [
        "candle",
        "pcb3",
        "capsules",
        "pipe_fryum",
        "pcb4",
        "macaroni2",
        "pcb2",
        "chewinggum",
        "macaroni1",
        "cashew",
        "fryum",
        "pcb1",
    ],
    "MPDD": [
        "connector",
        "tubes",
        "metal_plate",
        "bracket_white",
        "bracket_brown",
        "bracket_black",
    ],
    "BTAD": ["01", "02", "03"],
}

# Root folder for testing data
root_dir = "testing_data_folder"

def create_testing_folders():
    # Two top-level folders
    for category in ["anomaly", "normal"]:
        for dataset_name, classes in CLASS_NAMES.items():
            dataset_path = os.path.join(root_dir, category, dataset_name)
            os.makedirs(dataset_path, exist_ok=True)
            
            for cls in classes:
                class_path = os.path.join(dataset_path, cls)
                os.makedirs(class_path, exist_ok=True)

    print(f"Full 'anomaly' and 'normal' folder structure created inside '{root_dir}'.")
