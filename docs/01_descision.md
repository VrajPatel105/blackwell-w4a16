# Descision for block size

decided to go with 256 threads as usual.

The main descision came when i had to decide on considering what block size do i select.

We have to split up the W matrix into blocks so that we have as much SM's participate as possible.

The W size = 4096 x 4096, there are other sizes, but for this example, i am using this size as a reference

We measure the peak ceiling by comparing the bytes required / bytes moved. and a ratio would never go above 100% as above 100 would mean that we moved fewer bytes than we needed which is not possible.

So, in our fixtures, the W is packed as 16 bytes of first col, in row form then in that same row's continuation there will be second col's 16 bytes. 

each thread reads 16 bytes


since there are 256 threads used, i thought if each thread will read 16 bytes, i can have 256 thread work at once so the thread per block will cover total area of 256 x 32 codes = 8192 which is first two rows of packed W.
This is not a good block size because the peak ceiling that we calculate is : 

one thread never leaves the col it was assigned to. 
Where does it write the partial sum? it will write it to the global memory. and since this was very bad design, i choose to select a better block size.


Then took block size 128 x 128. here two thread will work on same col, and each thread will work for 2 32 codes. so we are using thread coarsening = 2.

We can calculate the ceiling by calculating the total write and read this kernel ever has to do.. (ignore the small scale reads etc)

K = 4096 and our block size [0] = 128. so there will be 4096 / 128 = 32 K slices. where each slice's col has two thread working.

so, when the thread writes the partial sum to global memory, there will be a 32 x 4096 matrix formed for partial sums. and each of this is fp32 partial sum.

therfore, 32 x 4096 x 4 bytes = 524288 bytes = 0.5 mib (this is just for writing to hbm). 
now read will also take the same. so in total read and write for partial sums will be 0.5 + 0.5 = 1 mib.
And for W, it will be 4096 x 4096 x 0.5 bytes (this is int4 (4 bits)) : 8388608 bytes = 8.3 mib.

Now, if we calculate the total this kernel every has in total: it's 8.3 + 1 = 9.3 mib. 

And the kernel's bytes required is W which is 8.3 mib. 

SO, applying that formula from above, 8.3 / 9.3 = 0.89 = 89% of ceiling.




Then i also tried a bigger block size 256 x 128. here two thread will still work on same col, but each thread will work for 4 32 codes. so we are using thread coarsening = 4.

K = 4096 and our block size [0] = 256. so there will be 4096 / 256 = 16 K slices. where each slice's col has two thread working.

so, when the thread writes the partial sum to global memory, there will be a 16 x 4096 matrix formed for partial sums. and each of this is fp32 partial sum.

therfore, 16 x 4096 x 4 bytes = 262144 bytes = 0.25 mib (this is just for writing to hbm). 
now read will also take the same. so in total read and write for partial sums will be 0.25 + 0.25 = 0.5 mib.
And W stays the same, 8.3 mib.

Now, if we calculate the total this kernel every has in total: it's 8.3 + 0.5 = 8.8 mib.

And the kernel's bytes required is W which is 8.3 mib.

SO, applying that formula from above, 8.3 / 8.8 = 0.94 = 94% of ceiling.