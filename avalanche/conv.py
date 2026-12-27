import numpy as np

# we use padding to cover boundry elements neatly 
def conv2d_naive(image,kernel,stride=1,padding=0): # kernel scans the whole image as a filter
    if image.ndim == 2 and kernel.ndim == 2:
        image=image[None,:,:]
        kernel=kernel[None,:,:]

    image=np.pad(image,((0,0),(padding,padding),(padding,padding)))
    kh,kw=kernel.shape[1:]
    output_height=((image.shape[1]-kh)//stride)+1
    output_width=((image.shape[2]-kw)//stride)+1
    output=np.zeros((output_height,output_width))

    for i in range(output_height):
        for j in range(output_width):
            row=i*stride
            col=j*stride
            output[i,j]=np.sum(image[:,row:row+kh,col:col+kw]*kernel)

    return output

def im2col(image,kh,kw,stride=1,padding=0): # better approach than above , efficient computation
    if image.ndim==2:
        image=image[None,None,:,:]
    elif image.ndim==3:
        image=image[None,:,:,:]

    channels=image.shape[1]
    image=np.pad(image,((0,0),(0,0),(padding,padding),(padding,padding)))
    windows=np.lib.stride_tricks.sliding_window_view(image,(kh,kw),axis=(2,3)) # some new function which helps rathar than two for loops
    windows=windows[:,:,::stride,::stride,:,:] # extracting according to stride
    windows=windows.transpose(0,2,3,1,4,5)
    windows=windows.reshape(-1,channels*kh*kw)
    return windows

def conv2d_im2col(image,kernel,stride=1,padding=0):
    result,_=_conv2d(image,kernel,stride,padding)
    return result

def _conv2d(image,kernel,stride,padding):
    single=image.ndim==2 and kernel.ndim==2
    if single:
        image=image[None,None,:,:]
        kernel=kernel[None,None,:,:]

    batch,_,height,width=image.shape
    filters,channels,kh,kw=kernel.shape
    windows=im2col(image,kh,kw,stride,padding)
    weights=kernel.reshape(filters,channels*kh*kw)
    result=windows@weights.T

    output_height=((height-kh+2*padding)//stride)+1
    output_width=((width-kw+2*padding)//stride)+1
    result=result.reshape(batch,output_height,output_width,filters).transpose(0,3,1,2)

    if single:
        return result[0,0],windows
    return result,windows

def col2im(patch_grads,image_shape,kh,kw,stride=1,padding=0): # very hard to write
    batch,channels,height,width=(1,)*(4-len(image_shape))+image_shape
    oh=(height+2*padding-kh)//stride+1
    ow=(width+2*padding-kw)//stride+1
    patches=patch_grads.reshape(batch,oh,ow,channels,kh,kw).transpose(0,3,1,2,4,5)
    image=np.zeros((batch,channels,height+2*padding,width+2*padding),dtype=patch_grads.dtype)

    # Put each kernel position back into the image and add where patches overlap.
    for i in range(kh):
        for j in range(kw):
            image[:,:,i:i+oh*stride:stride,j:j+ow*stride:stride]+=patches[:,:,:,:,i,j]

    return image[:,:,padding:padding+height,padding:padding+width].reshape(image_shape)
