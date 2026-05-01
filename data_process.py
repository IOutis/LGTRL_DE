import numpy as np
import os
import random
import gc

from utils import utils
from utils.readers import InHospitalMortalityReader
from utils.preprocessing import Discretizer, Normalizer
from utils.DataLoader import convert_5fold_mimic_FIXED

# MEMORY OPTIMIZATION PARAMETERS
BATCH_SIZE = 500  # Process 500 samples at a time (reduces memory usage)
NORMALIZER_SAMPLE_SIZE = 500  # Use 500 samples to fit normalizer
TARGET_TIMESTEPS = 48

small_part = False
arg_timestep = 1.0

data_path = './data/row_data/'
demo_path = './data_1/row_data/demographics/'
save_data_path = './data/processed_data/'

os.makedirs(save_data_path, exist_ok=True)
os.makedirs(os.path.join(save_data_path, '5fold'), exist_ok=True)

print(" MEMORY-EFFICIENT MIMIC-IV DATA PROCESSING")
print(f"Batch size: {BATCH_SIZE} samples")
print(f"Target timesteps: {TARGET_TIMESTEPS}")

print("\n[STEP 1/6] Initializing data readers...")
train_reader = InHospitalMortalityReader(
    dataset_dir=os.path.join(data_path, 'train'),
    listfile=os.path.join(data_path, 'train_listfile_1.csv'),
    period_length=48.0
)

val_reader = InHospitalMortalityReader(
    dataset_dir=os.path.join(data_path, 'train'),
    listfile=os.path.join(data_path, 'val_listfile.csv'),
    period_length=48.0
)

test_reader = InHospitalMortalityReader(
    dataset_dir=os.path.join(data_path, 'test'),
    listfile=os.path.join(data_path, 'test_listfile.csv'),
    period_length=48.0
)

n_train = train_reader.get_number_of_examples()
n_val = val_reader.get_number_of_examples()
n_test = test_reader.get_number_of_examples()

print(f"  Train: {n_train} examples")
print(f"  Val: {n_val} examples")
print(f"  Test: {n_test} examples")
print(f"  Total: {n_train + n_val + n_test} examples")

print("\n[STEP 2/6] Initializing discretizer and normalizer...")
discretizer = Discretizer(
    timestep=arg_timestep,
    store_masks=True,
    impute_strategy='previous',
    start_time='zero'
)

discretizer_header = discretizer.transform(train_reader.read_example(0)["X"])[1].split(',')
cont_channels = [i for (i, x) in enumerate(discretizer_header) if x.find("->") == -1]

normalizer = Normalizer(fields=cont_channels)
normalizer_state = 'ihm_normalizer'
normalizer_state = os.path.join(os.path.dirname(data_path), normalizer_state)

if os.path.exists(normalizer_state):
    print(f"  Loading normalizer from {normalizer_state}")
    normalizer.load_params(normalizer_state)
else:
    print(f"  Normalizer not found. Fitting on {NORMALIZER_SAMPLE_SIZE} samples...")
    from tqdm import tqdm
    normalizer_data = []
    for i in tqdm(range(min(NORMALIZER_SAMPLE_SIZE, n_train)), 
                  desc="  Sampling"):
        ret = train_reader.read_example(i)
        X_dis = discretizer.transform(ret["X"])[0]
        if len(X_dis) > 0:
            normalizer_data.append(X_dis)
        
        if i % 100 == 0:
            gc.collect()
    
    normalizer.estimate_params(normalizer_data)
    print("  ✓ Normalizer fitted")
    del normalizer_data
    gc.collect()

print("\n[STEP 3/6] Loading demographics...")

# Instead of loading all demographics, create a LOOKUP FUNCTION
def load_demographic_file(subject_id, episode):
    """Load single demographic file on-demand"""
    filename = f"{subject_id}_episode{episode}.txt"
    filepath = os.path.join(demo_path, filename)
    
    if not os.path.exists(filepath):
        return np.zeros(12), np.zeros(128)
    
    try:
        with open(filepath, "r") as f:
            header = f.readline().strip().split(',')
            if header[0] != "Icustay":
                return np.zeros(12), np.zeros(128)
            data = f.readline().strip().split(',')
        
        if len(data) <= 1:
            return np.zeros(12), np.zeros(128)
        
        # Handle missing values
        if data[3] == '' or data[3] == 'nan':
            data[3] = '60.0'
        if data[4] == '' or data[4] == 'nan':
            data[4] = '170.0'
        if data[5] == '' or data[5] == 'nan':
            data[5] = '70.0'
        
        # Build demographic vector (12 dims)
        demo = np.zeros(12)
        
        # Ethnicity one-hot (0-4)
        try:
            ethnicity_idx = int(float(data[1]))
            if 0 <= ethnicity_idx < 5:
                demo[ethnicity_idx] = 1
            else:
                demo[0] = 1
        except:
            demo[0] = 1
        
        # Gender one-hot (5-8)
        try:
            gender_idx = int(float(data[2]))
            if 0 <= gender_idx < 4:
                demo[5 + gender_idx] = 1
            else:
                demo[5] = 1
        except:
            demo[5] = 1
        
        # Age, Height, Weight (9-11) - will normalize later
        demo[9] = float(data[3])
        demo[10] = float(data[4])
        demo[11] = float(data[5])
        
        # Diagnosis (128 dims)
        try:
            if len(data) >= 134:
                diag = np.array([int(float(x)) for x in data[6:134]], dtype=int)
            else:
                diag = np.zeros(128, dtype=int)
        except:
            diag = np.zeros(128, dtype=int)
        
        return demo, diag
    
    except Exception as e:
        return np.zeros(12), np.zeros(128)

# Compute normalization statistics for demographics
print("  Computing demographic normalization statistics...")
age_vals, height_vals, weight_vals = [], [], []

demo_files = [f for f in os.listdir(demo_path) if f.endswith('.txt')]
print(f"  Found {len(demo_files)} demographic files")

# Sample 1000 files to compute stats (faster than loading all)
sample_files = random.sample(demo_files, min(1000, len(demo_files)))

for filename in sample_files:
    subject_id = filename.split('_')[0]
    episode = filename.split('_')[1].replace('episode', '').replace('.txt', '')
    demo, _ = load_demographic_file(subject_id, episode)
    
    age_vals.append(demo[9])
    height_vals.append(demo[10])
    weight_vals.append(demo[11])

# Compute statistics
age_mean, age_std = np.mean(age_vals), np.std(age_vals)
height_mean, height_std = np.mean(height_vals), np.std(height_vals)
weight_mean, weight_std = np.mean(weight_vals), np.std(weight_vals)

age_std = age_std if age_std > 1e-7 else 1e-7
height_std = height_std if height_std > 1e-7 else 1e-7
weight_std = weight_std if weight_std > 1e-7 else 1e-7

print(f"  Age: mean={age_mean:.2f}, std={age_std:.2f}")
print(f"  Height: mean={height_mean:.2f}, std={height_std:.2f}")
print(f"  Weight: mean={weight_mean:.2f}, std={weight_std:.2f}")

def normalize_demographics(demo):
    """Apply normalization to demographics"""
    demo[9] = (demo[9] - age_mean) / age_std
    demo[10] = (demo[10] - height_mean) / height_std
    demo[11] = (demo[11] - weight_mean) / weight_std
    return demo

print("  ✓ Demographics ready (on-demand loading)")


def process_partition_batched(reader, partition_name, n_samples):
    """Process partition in batches to avoid OOM"""
    print(f"\n[{partition_name.upper()}] Processing {n_samples} samples in batches...")
    
    # Output arrays - will save to disk incrementally
    sequences_file = save_data_path + f"{partition_name}.npy"
    static_file = save_data_path + f"static_{partition_name}.npy"
    los_file = save_data_path + f"los_{partition_name}.npy"
    diagnosis_file = save_data_path + f"diagnosis_{partition_name}.npy"
    
    # Create temporary directory for chunks
    temp_dir = save_data_path + f"temp_{partition_name}_chunks"
    os.makedirs(temp_dir, exist_ok=True)
    
    num_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE
    
    all_labels = []
    all_static = []
    all_diagnosis = []
    sequence_stats = []
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min((batch_idx + 1) * BATCH_SIZE, n_samples)
        batch_size = end_idx - start_idx
        
        print(f"\n  Batch {batch_idx + 1}/{num_batches} (samples {start_idx}-{end_idx})...")
        
        # Read batch
        batch_sequences = []
        batch_labels = []
        batch_static = []
        batch_diagnosis = []
        
        for i in range(start_idx, end_idx):
            # Read sample
            ret = reader.read_example(i)
            X = ret["X"]
            t = ret["t"]
            label = ret["y"]
            name = ret["name"]
            
            # Discretize
            X_dis = discretizer.transform(X, end=t)[0]
            
            # Normalize
            if normalizer is not None:
                X_norm = normalizer.transform(X_dis)
            else:
                X_norm = X_dis
            
            # Pad/truncate to TARGET_TIMESTEPS
            seq_len = len(X_norm)
            sequence_stats.append(seq_len)
            
            if seq_len >= TARGET_TIMESTEPS:
                X_final = X_norm[:TARGET_TIMESTEPS]
            else:
                # Pad with zeros
                num_features = X_norm.shape[1]
                padding = np.zeros((TARGET_TIMESTEPS - seq_len, num_features))
                X_final = np.vstack([X_norm, padding])
            
            # Extract demographics
            subject_id, episode, _ = name.split('_', 2)
            demo, diag = load_demographic_file(subject_id, episode)
            demo = normalize_demographics(demo.copy())
            
            # Combine demo + diag for static data
            static = np.hstack([demo, diag])
            
            # Store
            batch_sequences.append(X_final)
            batch_labels.append(label)
            batch_static.append(static)
            batch_diagnosis.append(diag)
            
            if (i - start_idx + 1) % 100 == 0:
                print(f"    Processed {i - start_idx + 1}/{batch_size} in batch...")
        
        # Convert batch to numpy arrays
        batch_sequences = np.array(batch_sequences)  # (batch_size, 48, 76)
        batch_labels = np.array(batch_labels).reshape(-1, 1)  # (batch_size, 1)
        batch_static = np.array(batch_static)  # (batch_size, 140)
        batch_diagnosis = np.array(batch_diagnosis)  # (batch_size, 128)
        
        # Save chunk
        chunk_file = os.path.join(temp_dir, f'seq_chunk_{batch_idx}.npy')
        np.save(chunk_file, batch_sequences)
        
        # Accumulate labels, static, diagnosis (small arrays)
        all_labels.append(batch_labels)
        all_static.append(batch_static)
        all_diagnosis.append(batch_diagnosis)
        
        print(f"    ✓ Chunk saved: {batch_sequences.shape}")
        
        # Free memory
        del batch_sequences, batch_labels, batch_static, batch_diagnosis
        gc.collect()
    
    print(f"\n  Combining {num_batches} chunks...")
    
    # Combine labels, static, diagnosis (small enough to fit in memory)
    all_labels = np.vstack(all_labels)  # (n_samples, 1)
    all_static = np.vstack(all_static)  # (n_samples, 140)
    all_diagnosis = np.vstack(all_diagnosis)  # (n_samples, 128)
    
    # Save static data
    np.save(static_file, all_static)
    np.save(diagnosis_file, all_diagnosis)
    
    # Save LOS (placeholder zeros)
    los = np.zeros(len(all_labels))
    np.save(los_file, los)
    
    print(f"    ✓ Static saved: {all_static.shape}")
    print(f"    ✓ Diagnosis saved: {all_diagnosis.shape}")
    print(f"    ✓ LOS saved: {los.shape}")
    
    # Load and combine sequence chunks into object array format
    print(f"  Creating final sequence file (object array format)...")
    final_data = np.empty(n_samples, dtype=object)
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min((batch_idx + 1) * BATCH_SIZE, n_samples)
        batch_size = end_idx - start_idx
        
        # Load chunk
        chunk_file = os.path.join(temp_dir, f'seq_chunk_{batch_idx}.npy')
        chunk = np.load(chunk_file)
        
        # Convert to object array format: (sequence, label)
        for i in range(batch_size):
            global_idx = start_idx + i
            final_data[global_idx] = (chunk[i], all_labels[global_idx, 0])
        
        del chunk
        gc.collect()
        
        print(f"    Loaded chunk {batch_idx + 1}/{num_batches}")
    
    # Save final sequence file
    print(f"  Saving final sequence file...")
    np.save(sequences_file, final_data)
    
    # Print statistics
    print(f"\n  Sequence length statistics:")
    print(f"    Min: {min(sequence_stats)}, Max: {max(sequence_stats)}")
    print(f"    Mean: {np.mean(sequence_stats):.2f}, Median: {np.median(sequence_stats):.2f}")
    print(f"    Padded: {sum(1 for l in sequence_stats if l < TARGET_TIMESTEPS)}")
    print(f"    Truncated: {sum(1 for l in sequence_stats if l > TARGET_TIMESTEPS)}")
    
    # Clean up temp directory
    print(f"  Cleaning up temporary files...")
    for batch_idx in range(num_batches):
        chunk_file = os.path.join(temp_dir, f'seq_chunk_{batch_idx}.npy')
        if os.path.exists(chunk_file):
            os.remove(chunk_file)
    os.rmdir(temp_dir)
    
    print(f"  ✅ {partition_name.upper()} complete!")
    print(f"    Sequences: {sequences_file} - {final_data.shape}")
    print(f"    Static: {static_file} - {all_static.shape}")
    print(f"    Diagnosis: {diagnosis_file} - {all_diagnosis.shape}")
    
    return final_data, all_labels

# Process each partition
print(" PROCESSING PARTITIONS")

print("\n[STEP 4/6] Processing TRAIN partition...")
train_data, train_labels = process_partition_batched(train_reader, "train", n_train)

print("\n[STEP 5/6] Processing VAL partition...")
val_data, val_labels = process_partition_batched(val_reader, "val", n_val)

print("\n[STEP 6/6] Processing TEST partition...")
test_data, test_labels = process_partition_batched(test_reader, "test", n_test)

print(" CREATING 5-FOLD CROSS-VALIDATION SPLITS")
print("="*70)

try:
    data_path = "./data/processed_data/"

    convert_5fold_mimic_FIXED(
        train_file      = data_path + "train.npy",
        train_demo_file = data_path + "static_train.npy",
        train_los_file  = data_path + "los_train.npy",
        train_diag_file = data_path + "diagnosis_train.npy",
        save_path       = data_path + "5fold/"
    )


    print("✓ 5-fold splits created successfully!")
except Exception as e:
    print(f"✗ Error creating 5-fold splits: {e}")
    import traceback
    traceback.print_exc()

print(" DATA PROCESSING COMPLETE!")
print(f"\nProcessed files saved to: {save_data_path}")
print("\nFiles created:")
print("  ✓ train.npy, val.npy, test.npy (time-series data)")
print("  ✓ static_train.npy, static_val.npy, static_test.npy (demographics)")
print("  ✓ diagnosis_train.npy, diagnosis_val.npy, diagnosis_test.npy (diagnoses)")
print("  ✓ los_train.npy, los_val.npy, los_test.npy (length-of-stay placeholders)")
print("  ✓ 5fold/ directory with cross-validation splits")
print("\nMemory usage summary:")
print(f"  Train samples: {n_train}")
print(f"  Val samples: {n_val}")
print(f"  Test samples: {n_test}")
print(f"  Batch size used: {BATCH_SIZE}")
print("\nNext steps:")
print("  1. Verify data: python -c \"import numpy as np; d=np.load('./data/processed_data/train.npy', allow_pickle=True); print(d.shape, d[0][0].shape)\"")
print("  2. Train model: python train_enhanced.py --fold 1")
print("\n" + "="*70)