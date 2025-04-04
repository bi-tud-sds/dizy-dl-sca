from dizy import xor_key_part, gen_round_constants, state_to_str, const_add, apply_sbox
from dizy import Variant

debug = False

def int_to_bytearray(num: int, length_in_bytes: int):
    return bytearray(num.to_bytes(length_in_bytes, byteorder='big'))

def bytearray_to_int(bytearr: bytearray):
    return int.from_bytes(bytearr, byteorder='big')

def int_to_bits(n: int, bit_length: int):
    """
    Converts an integer to a binary string with a specified number of bits.
    
    Parameters:
    - n: The integer to be converted.
    - bit_length: The number of bits the binary string should have.
    
    Returns:
    - A binary string representing the integer with the specified number of bits.
      Leading zeros are added if necessary to reach the desired bit length.
    """
    # Convert the integer to a binary string and remove the "0b" prefix
    binary_str = bin(n)[2:]

    # Add leading zeros if necessary to match the specified bit length
    return binary_str.zfill(bit_length)

def bytearray_to_bits(byte_arr, bit_length):
    """
    Converts a bytearray to a binary string with a specified number of bits.
    
    Parameters:
    - byte_arr: The bytearray to be converted.
    - bit_length: The number of bits the binary string should have.
    
    Returns:
    - A binary string representing the bytearray with the specified number of bits.
      Leading zeros are added if necessary to reach the desired bit length.
    """
    # Convert the bytearray to a binary string
    binary_str = ''.join(format(byte, '08b') for byte in byte_arr)
    
    # Add leading zeros if necessary to match the specified bit length
    return binary_str.zfill(bit_length)

def sbox_output(initial_state: int, key: int, variant: Variant):
    """Returns the cipher state after the first sbox mapping operation during the cipher initialization phase."""
    global debug
    state = initial_state
    round_constants = gen_round_constants()
    UPPER_SIZE, LOWER_SIZE = {
        Variant.DIZY_80: (48, 32),
        Variant.DIZY_128: (64, 64)
    }[variant]
    if debug: print("====== INITIALIZE: Adding upper 'key' part ======")
    if debug: print(f"State initial: {state_to_str(state, variant)}")
    # Get Upper Key Part
    upper = (key >> LOWER_SIZE)
    state = xor_key_part(state, upper, UPPER_SIZE, variant)
    if debug: print(f"State after:   {state_to_str(state, variant)}")
    if debug: print("====== Round 0 OPERATION: Adding Round Constant ======")
    if debug: print(f"Input state: {state_to_str(state, variant)}")
    state = const_add(state, round_constants[0], variant)
    if debug: print(f"Output state: {state_to_str(state, variant)}")
    if debug: print("====== Round 0 OPERATION: Sbox ======")
    if debug: print(f"Input state: {state_to_str(state, variant)}")
    state = apply_sbox(state, variant)
    if debug: print(f"Output state: {state_to_str(state, variant)}")
    return state

def extract_groups(state, variant):
    "Returns a list of 5-bit groups of the input state."
    no_groups = variant.get_state_size() // 5
    return [(state >> (i * 5)) & 0b11111 for i in range(no_groups)]
