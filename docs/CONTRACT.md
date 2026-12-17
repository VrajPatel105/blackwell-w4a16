# W4A16 contract

# what is being computed

C[M, N] = A[M, K] . dequant(W[K, N])

- A and C are fp16 row major. We accumulate in fp32 and round to fp16 only when writing C back.
- test shapes (K x N): 4096 x 4096, 4096 x 1024, 4096 x 14336, 14336 x 4096.
- M is 1, 2, 4, 8, 16, 32, 64, 128, plus one odd value (3 or 17).
- K is a multiple of 128 and N is a multiple of 32. All four shapes satisfy this.

# what a stored number means

since we are using int4 (4 bits, 0.5 bytes), a 32-bit register holds 8 of them. I call the stored 4-bit number a code (0 to 15). It is not the real weight yet.

We map the code 8 to real zero, so quantization is symmetric. See the image below.

![hex to decimal mapping](/images/hex_decimal_mapping.png)

So the integer is code - 8, and the real weight is (code - 8) x scale. Example: code B (11) gives 3 x scale.

How the scale is chosen when quantizing is tbd, it gets decided when the oracle is built.

# groups and scales

- one fp16 scale per 128 consecutive k values of one column.
- we do not multiply every weight by its scale. For one group we add up the 128 products a x (code - 8) and multiply that sum once by the scale. For K = 4096 that is 32 scale multiplications per output instead of 4096.
- the oracle dequantizes every weight and multiplies (the straightforward answer). The kernel uses the shortcut. They should agree up to rounding.

# a piece

A piece (my own terminology) is 16 bytes, which is 4 words of 32 bits, which is 32 codes: 32 consecutive k values of one column.

- a column has K/32 pieces (128 for K = 4096).
- 16 bytes is the widest single load a thread can do.
- one group is 4 pieces, so a thread uses the same scale for 4 loads in a row.

# within one word

A thread cannot read a single 4-bit slot with a load. It reads the whole register and pulls out the slot it wants with shift and mask.

Take 0xF3A1D and say we want A. We shift right by 8 bits and get 0xF3A (this pushes out everything behind A). Then we AND with 0xF (1111 in binary), which clears everything in front of A, and we get 0xA. That is 2 operations, plus one more to subtract 8. For slot s of a real word: shift right by 4 x s, AND with 0xF.

We can get two codes at once. A 32-bit register can hold two fp16 numbers (lower half and upper half), and CUDA has instructions that work on both halves. So we use the mask 0x000F000F after the shift. It gives slot j in the lower half and slot j + 4 in the upper half.

Those two codes get multiplied with a[k] and a[k+1], so we want them to be neighbours along K. That is why the slots, from the lowest bits up, hold k offsets in this odd/even order:

0 2 4 6 | 1 3 5 7

Shifting by 0, 4, 8, 12 then gives the pairs (0,1), (2,3), (4,5), (6,7).

# where pieces go in memory

piece index: p x N + c (p is the piece position along K, c is the column)
byte offset: 16 x (p x N + c)

Row major over pieces: the column is the fast index.

- thread t of a warp works on column n0 + t (n0 a multiple of 32) and loads the piece at position p. So the warp's 32 pieces are one continuous 512 byte block, which is 16 sectors, fully used.
- if we stored column by column, neighbouring pieces would be 2048 bytes apart (K = 4096), every 16 byte piece would take a whole 32 byte sector, and half of the fetched memory would be wasted.
- the base address is aligned to at least 32 bytes.

total size of W: K x N / 2 bytes

# where scales go in memory

S[g][n] has g = k / 128, so K/128 rows and N columns, stored row by row (n fastest). Byte offset: 2 x (g x N + n).

The warp's 32 scales for one group are 32 neighbouring fp16 values: 64 contiguous bytes (2 sectors).

# oracle and harness

- oracle: random fp16 A and W, quantize W, pack it as above, compute the expected C from the dequantized weights with fp32 accumulation, saved for every shape and M. Quantize and pack are kept as two separate steps.
- harness: same as the attention decode project (NaN poisoned output, compare before timing, L2 flush, measured ceilings, one launcher per kernel). The stub kernel fails everywhere at the start.

# still tbd

- the scale rule when quantizing, and whether the code for -8 can appear
- the comparison tolerance
- the order of the 4 words inside a piece (default: word 0 holds the first 8 k values, word 1 the next 8, and so on)

This layout is for the stage 1 kernel (CUDA cores). The tensor core kernel will probably need a second packing, which is why quantize and pack are separate.