import chipwhisperer as cw
import numpy as np
import os
from src.utils import int_to_bytearray

def convert(proj_path, output_path, logger):
    proj = cw.open_project(f'{proj_path}/capture')

    # Set parameters for data extraction
    NO_OF_SAMPLES = 150         # Number of trace samples to extract
    KEY_BYTES = 16              # 128 bits = 16 bytes for the key
    IV_BYTES = 16               # IV length in bytes
    INITIAL_STATE_BYTES = 20    # Initial state length in bytes

    # Number of collected traces
    n_traces = len(proj.traces)

    # Define the structured array dtype.
    # 'power_trace' is an array of 150 float64 values.
    # 'key', 'iv', and 'initial_state' are stored as fixed-length arrays of unsigned bytes.
    dtype = np.dtype([
        ('power_trace', np.float64, (NO_OF_SAMPLES,)),
        ('key', np.uint8, (KEY_BYTES,)),
        ('iv', np.uint8, (IV_BYTES,)),
        ('initial_state', np.uint8, (INITIAL_STATE_BYTES,))
    ])

    # Create an empty structured array to hold all records
    data = np.empty(n_traces, dtype=dtype)

    # Loop over each trace in the project and populate the structured array
    for i, trace in enumerate(proj.traces):
        # Extract the first 150 samples from the power trace
        trace_wave = np.array(trace.wave, dtype=np.float64)[:NO_OF_SAMPLES]

        # Convert the key to a byte array (16 bytes for a 128-bit key)
        key_bytes = np.frombuffer(int_to_bytearray(trace.key, KEY_BYTES), dtype=np.uint8)

        # The textin field contains both the IV and the initial state.
        # Convert it to a bytearray of the combined length (IV + initial state)
        textin_bytes = int_to_bytearray(trace.textin, IV_BYTES + INITIAL_STATE_BYTES)
        textin_arr = np.frombuffer(textin_bytes, dtype=np.uint8)
        iv_bytes = textin_arr[:IV_BYTES]
        initial_state_bytes = textin_arr[IV_BYTES:IV_BYTES + INITIAL_STATE_BYTES]

        # Store the extracted data in the structured array
        data[i] = (trace_wave, key_bytes, iv_bytes, initial_state_bytes)

    logger.info(f"Successfully processed {n_traces} traces.")

    # Save the structured array to a single NPY file
    os.makedirs(output_path, exist_ok=True)
    np.save(os.path.join(output_path, 'processed_data.npy'), data)
    logger.info("Data successfully saved to 'processed_data.npy'")