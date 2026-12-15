# Argmin

**Argmin** gives the position of the smallest value in an array. In a nearest-neighbor search, each entry holds the distance to one candidate. The minimum gives the distance to the closest candidate, and argmin identifies the candidate itself.

## How the order of the inputs matters

The distances below are listed in the same order as the candidates, starting at index zero.

| Index | Candidate | Distance |
| --- | --- | --- |
| 0 | A | 4.5 |
| 1 | B | 1.2 |
| 2 | C | 3.0 |
| 3 | D | 1.2 |

Candidates B and D are equally close. The **first occurrence** of the minimum is at index $1$, so B is selected. Swapping B and D would leave the distances and the returned index unchanged, but the selected candidate would now be D.

## Why a smaller index alone is insufficient

The index breaks a tie only when the values are equal. If D moves closer and its distance falls to $1.1$, the answer changes to $3$ even though B appears earlier.

In this example, the starter code reserves space for both a distance and an original index from each block. A list of distances loses the identities of the candidates. A list of indices loses the information needed to compare them.

## Which index reaches the output

With 600 entries and 256 threads per block, three blocks cover the input. The last block covers indices 512 through 599.

A minimum at index 517 is at position five within that block. Its block is at position two in the list of block results. Those three numbers refer to different things.

If that value is the unique minimum across all 600 entries, the answer is $517$. If index 42 holds the same minimum, the answer is $42$. The order in which blocks finish has no bearing on which entry appeared first in the array.