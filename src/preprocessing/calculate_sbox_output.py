import os
import numpy as np
from src.utils import sbox_output, extract_groups, bytearray_to_int
from config.config import DATA_PROCESSED_DIR
from src.dizy import Variant

def calculate(output_path, logger):
    # Load the original dataset
    data = np.load(os.path.join(DATA_PROCESSED_DIR, 'processed_data.npy'))

    # Define the 32 new column names
    variant = Variant.DIZY_128
    no_groups = variant.get_state_size() // 5
    new_fields = [f'sbox_out_grp{i}' for i in range(no_groups)]

    # Extend the original dtype with the new fields (uint8 for 5-bit groups)
    original_dtype = data.dtype
    new_dtype = original_dtype.descr + [(field, 'u1') for field in new_fields]

    # Create a new array with the extended dtype
    new_data = np.empty(data.shape, dtype=new_dtype)

    # Copy original fields to the new array
    for field in original_dtype.fields:
        new_data[field] = data[field]

    # Compute the new columns for each row
    for i in range(len(data)):
        # Extract key and initial_state as byte arrays
        key_bytes = data['key'][i]
        initial_state_bytes = data['initial_state'][i]

        # Convert to integers (big-endian)
        key = bytearray_to_int(bytearray(key_bytes))
        initial_state = bytearray_to_int(bytearray(initial_state_bytes))

        # Compute intermediate state (sbox_output of first round)
        state = sbox_output(initial_state, key, Variant.DIZY_128)

        # Extract 32 groups of 5 bits each
        groups = extract_groups(state, Variant.DIZY_128)

        # Assign groups to the new fields
        for j, group in enumerate(groups):
            new_data[new_fields[j]][i] = group

    # Save the extended dataset
    np.save(os.path.join(output_path, 'extended_data.npy'), new_data)
    logger.info("Extended data saved to 'extended_data.npy'")