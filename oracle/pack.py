# the quantize file will give us codes from 0 to 15, one per weight and scales. 
# our kernel reads them byte by byte in hex..  read contract.md for more informtaion

import torch

def pack(codes):

    # codes : [K , N] - values 0 to 15

    K = codes.shape[0]
    N = codes.shape[1]

    SLOT_TO_OFFSET = [0,2,4,6,1,3,5,7]

    assert K % 32 == 0, "K not a multiple of 32"
    output = torch.full((K * N // 2,), 0, dtype=torch.uint8)
    
    for c in range(0, N):

        for piece in range(0, K // 32):
            # piece has 4 words. 
            piece_start_index = 32 * piece

            for word in range(0, 4):
                # for each word, it's 8 codes. which is 32 bits.
                word_start_index = piece_start_index + 8 * word
                word_value = 0

                for slot in range(0, 8):
                    # each of those 8 codes.

                    curr_code_index = word_start_index + SLOT_TO_OFFSET[slot]
                    shift = slot * 4
                    val = int(codes[curr_code_index, c])
                    new_val = val << shift
                    word_value |= new_val

                output_index = 16 * (piece * N + c) + 4 * word
                for j in range(4):
                    output[output_index + j] = (word_value >> (8 * j)) & 0xFF


    return output
