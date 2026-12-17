# main task

our main task of this project is to write a kernel that computes the linear layers faster with w4a16.

For those who dont know, a transformer has multiple linear layers. A linear layer is a learned weight matrix plus the multiply by it.

- we are going to use the llama 3 8B arch. it's decoder only, with 32 blocks.

There are 7 linear layers in every block:

- Q projection : 4096 x 4096
- K projection : 4096 x 1024
- V projection : 4096 x 1024
- O projection : 4096 x 4096
- Gate : 4096 x 14336 (for swiglu)
- Up : 4096 x 14336
- Down : 14336 x 4096

plus one more at the very end of the model, outside the blocks:

- Output head : 4096 x 128256

Our main task is to compute output = input . dequant(W)

- here, we are quantizing the weights, which is what the W4 stands for. The A16 means the activations stay in fp16.

for the main contract, please review docs/CONTRACT.md