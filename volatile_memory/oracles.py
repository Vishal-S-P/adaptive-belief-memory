import numpy as np

def exact(task,batch):
    """Oracle knows true rate path, never hidden side. Scores current state."""
    p=np.full(batch.n,.5);out=[]
    for t,sign in enumerate(batch.sign):
        if task.name=='endless':
            p=np.where(sign!=0,(sign+1)/2,p)
        else:
            if t:p=batch.epsilon[t]+(1-2*batch.epsilon[t])*p
            likelihood_right=np.where(sign==1,task.q,np.where(sign==-1,1-task.q,1.))
            likelihood_left=np.where(sign==-1,task.q,np.where(sign==1,1-task.q,1.))
            p=p*likelihood_right/(p*likelihood_right+(1-p)*likelihood_left)
        out.append(p.copy())
    return np.stack(out)

def mixture(signs,q,rates,nu=0):
    T,B=signs.shape;M=len(rates);b=np.full((B,M,2),1/(2*M));out=[];weights=[]
    for t,sign in enumerate(signs):
        if t:
            e=np.asarray(rates)[None,:,None]
            b=(1-e)*b+e*b[:,:,::-1]
            b=(1-nu)*b+nu*b.sum(1,keepdims=True)/M
        likelihood=np.stack([np.where(sign==-1,q,np.where(sign==1,1-q,1)),np.where(sign==1,q,np.where(sign==-1,1-q,1))],-1)
        b*=likelihood[:,None,:];b/=b.sum((1,2),keepdims=True)
        out.append(b[:,:,1].sum(1));weights.append(b.sum(2))
    return np.stack(out),np.stack(weights)
