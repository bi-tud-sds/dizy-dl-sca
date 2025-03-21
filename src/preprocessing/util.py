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
