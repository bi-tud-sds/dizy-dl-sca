from src.dizy import Variant, gen_round_constants

# Define the S-box and its inverse
SBOX = [0x00, 0x04, 0x0e, 0x09, 0x0d, 0x0b, 0x1e, 0x1b, 0x1c, 0x14, 0x13, 0x18, 
        0x17, 0x1d, 0x05, 0x0c, 0x0f, 0x11, 0x08, 0x15, 0x03, 0x1f, 0x19, 0x06, 
        0x10, 0x02, 0x16, 0x07, 0x1a, 0x0a, 0x01, 0x12]
INV_SBOX = [SBOX.index(i) for i in range(32)]

def get_key_bits(predicted_group, initial_state, round_constant, group_idx, variant=Variant.DIZY_128):
    """
    Calculate the 2-bit value of the upper key part given a predicted 5-bit S-box output group.

    Args:
        predicted_group (int): The predicted 5-bit S-box output (0 to 31).
        initial_state (int): The initial state of the cipher as an integer.
        round_constant (int): The round constant applied in the first round.
        group_idx (int): The index of the 5-bit group (0 to 31 for DIZY_128).
        variant (Variant): The DIZY variant (default: DIZY_128).

    Returns:
        int: The 2-bit value (0 to 3) of the upper key part for this group.
    """
    # Step 1: Invert the S-box to find the state before S-box application
    pre_sbox_group = INV_SBOX[predicted_group]

    # Step 2: Reverse the constant addition
    # Extract the 5-bit constant for this group and XOR to reverse it
    const = (round_constant >> (group_idx * 5)) & 0b11111
    pre_const_group = pre_sbox_group ^ const

    # Step 3: Extract the corresponding group from the initial state
    initial_group = (initial_state >> (group_idx * 5)) & 0b11111

    # Step 4: Compute the key bits
    # In DIZY, the key bits are XORed with the two MSBs of each group
    # pre_const_group = (initial_group & 0b00011) | (((initial_group >> 3) ^ key_bits) << 3)
    # Thus, (pre_const_group >> 3) = (initial_group >> 3) ^ key_bits
    # So, key_bits = (pre_const_group >> 3) ^ (initial_group >> 3)
    P_msbs = (pre_const_group >> 3) & 0b11  # Two MSBs of pre-constant group
    I_msbs = (initial_group >> 3) & 0b11    # Two MSBs of initial group
    key_bits = P_msbs ^ I_msbs

    return key_bits

# Example usage
if __name__ == "__main__":
    # Example parameters
    variant = Variant.DIZY_128
    initial_state = 27  # Example initial state
    round_constants = gen_round_constants()  # From dizy.py
    round_constant = round_constants[0]     # First round constant
    predicted_group = 7                     # Example S-box output
    group_idx = 0                           # First group

    # Calculate the 2-bit key part
    key_bits = get_key_bits(predicted_group, initial_state, round_constant, group_idx, variant)
    print(f"2-bit key part for group {group_idx}: {key_bits:02b}")

