"""Build integer pooling keys in lexicographic grid order."""
import torch


def unique_grid(grid, batch, depth, batch_count):
    if (type(depth) is not int or not 0 <= depth <= 16 or batch_count >= 2**15
            or depth*3 + batch_count.bit_length() > 63):
        return None
    # Pack batch and grid coordinates in lexicographic order.
    mask=(1<<depth)-1
    key=(((batch.long()<<depth)|grid[:,0].long())<<depth|grid[:,1].long())<<depth|grid[:,2].long()
    values,cluster,counts=torch.unique(key,sorted=True,return_inverse=True,return_counts=True)
    coordinates=torch.stack(((values>>(2*depth))&mask,(values>>depth)&mask,values&mask),-1)
    return coordinates,cluster,counts
