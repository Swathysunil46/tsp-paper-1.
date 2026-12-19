from dataclasses import dataclass
import numpy as np
_CF_OPS={}

def _compiled_ops(model,input_dim):
    """Cache graph-compiled prediction/gradient calls without changing the search steps."""
    import tensorflow as tf
    key=(id(model),int(input_dim))
    cached=_CF_OPS.get(key)
    if cached is not None and cached[0] is model:return cached[1],cached[2]
    @tf.function(input_signature=[tf.TensorSpec([None,input_dim],tf.float32)],reduce_retracing=True)
    def predict(values): return model(values,training=False)
    @tf.function(input_signature=[tf.TensorSpec([None,input_dim],tf.float32),tf.TensorSpec([None],tf.int32),
                                 tf.TensorSpec([None],tf.int32)],reduce_retracing=True)
    def prediction_and_gradient(values,base_class,target_class):
        with tf.GradientTape() as tape:
            tape.watch(values); probabilities=model(values,training=False)
            objective=tf.gather(probabilities,base_class,axis=1,batch_dims=1)-tf.gather(probabilities,target_class,axis=1,batch_dims=1)
            objective=tf.reduce_sum(objective)
        return probabilities,tape.gradient(objective,values)
    _CF_OPS[key]=(model,predict,prediction_and_gradient)
    return predict,prediction_and_gradient
@dataclass
class Feasibility:
    binary: tuple=()
    integer: tuple=()
    onehot_groups: tuple=()
    immutable: tuple=()
    tau: float=.25
    integer_transforms: tuple=()  # (feature_index, scaler_scale, scaler_offset)
    def project(self, candidate, original):
        z=np.clip(np.maximum(candidate,0),0,1).copy()
        for i in self.binary: z[i]=float(z[i]>=.5)
        for i in self.integer: z[i]=np.clip(np.rint(z[i]),0,1)
        for i,scale,offset in self.integer_transforms:
            raw=(z[i]-offset)/scale
            z[i]=np.clip(np.rint(raw)*scale+offset,0,1)
        for group in self.onehot_groups:
            z[list(group)]=0; z[group[int(np.argmax(candidate[list(group)]))]]=1
        for i in self.immutable: z[i]=original[i]
        return z
    def valid(self,z,orig):
        if not np.isfinite(z).all() or (z<0).any() or (z>1).any() or np.abs(z-orig).sum()>self.tau+1e-8:return False
        if any(z[i] not in (0.,1.) for i in self.binary):return False
        if any(z[i]!=round(z[i]) for i in self.integer):return False
        # z is stored as float32 after min-max scaling; inverse-transforming a
        # rounded integer can differ by a few e-6 through float32 roundoff.
        if any(abs((z[i]-offset)/scale-round((z[i]-offset)/scale))>1e-4 for i,scale,offset in self.integer_transforms):return False
        if any(round(float(z[list(g)].sum()))!=1 for g in self.onehot_groups):return False
        return all(z[i]==orig[i] for i in self.immutable)
def generate_counterfactual(model,x,feasibility,iterations=100,step_size=.01,seed=42,restart=0,
                            top_k=1,selection_noise=.05,target_strategy='second'):
    """Sparse targeted search; every candidate is projected and rechecked in-loop."""
    import tensorflow as tf
    x=np.asarray(x,dtype='float32'); predict,gradient=_compiled_ops(model,x.size)
    probabilities=predict(tf.convert_to_tensor(x[None])).numpy()[0]
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(restart)]))
    order=np.argsort(probabilities); base=int(order[-1]); target=int(order[-2])
    if target_strategy=='restart' and restart>0:
        target=int(rng.choice(order[:-1]))
    # Keep a latent point so projected integer and one-hot values can accumulate
    # sub-threshold movement across steps instead of being rounded away each time.
    latent=x.copy()
    if restart:
        latent += rng.normal(0.,step_size*.25,size=x.shape).astype('float32')
    z=feasibility.project(latent,x)
    if np.argmax(predict(tf.convert_to_tensor(z[None])).numpy()[0])!=base:
        return z if feasibility.valid(z,x) else None
    if np.abs(z-x).sum()>feasibility.tau:return None
    for iteration in range(iterations):
        current_probs=predict(tf.convert_to_tensor(z[None])).numpy()[0]
        if target_strategy=='least_dynamic':
            target=int(np.argmin(current_probs))
        elif target_strategy=='dynamic_second':
            target=int(np.argsort(current_probs)[-2])
        _,grad=gradient(tf.convert_to_tensor(z[None]),tf.convert_to_tensor([base],dtype=tf.int32),
                        tf.convert_to_tensor([target],dtype=tf.int32))
        grad=grad.numpy()[0]
        score=np.abs(grad)
        if selection_noise:
            score=score*(1+rng.uniform(-selection_noise,selection_noise,size=score.shape))
        k=max(1,min(int(top_k),len(score)))
        chosen=np.argpartition(score,-k)[-k:]
        direction=-np.sign(grad[chosen])
        if not np.any(direction):
            chosen=np.array([int(rng.integers(x.size))]); direction=np.array([rng.choice([-1.,1.])])
        alpha=float(step_size)
        for _ in range(12):
            candidate=latent.copy(); candidate[chosen]+=alpha*direction
            projected=feasibility.project(candidate,x)
            if np.abs(projected-x).sum()<=feasibility.tau+1e-8:
                latent=candidate; z=projected; break
            alpha*=.5
        else:
            return None
        flipped=int(np.argmax(predict(tf.convert_to_tensor(z[None])).numpy()[0]))!=base
        if flipped:
            return z if feasibility.valid(z,x) else None
    return None

def generate_counterfactuals(model,x,feasibility,count=4,iterations=100,step_size=.01,seed=42,
                             top_k=1,selection_noise=.05,target_strategy='second'):
    """Return distinct feasible flips using batched, independent restart trajectories."""
    import tensorflow as tf
    x=np.asarray(x,dtype='float32'); count=max(0,int(count))
    if count==0:return []
    if count==1:
        candidate=generate_counterfactual(model,x,feasibility,iterations,step_size,seed,0,top_k,selection_noise,target_strategy)
        return [] if candidate is None else [candidate]
    predict,gradient=_compiled_ops(model,x.size)
    probabilities=predict(tf.convert_to_tensor(x[None])).numpy()[0]
    base=int(np.argmax(probabilities)); order=np.argsort(probabilities); default_target=int(order[-2])
    latent=np.tile(x,(count,1)).astype('float32')
    targets=np.full(count,default_target,dtype=np.int32)
    for restart in range(1,count):
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),restart]))
        latent[restart]+=rng.normal(0.,step_size*.25,size=x.shape).astype('float32')
        if target_strategy=='restart':targets[restart]=int(rng.choice(order[:-1]))
    z=np.stack([feasibility.project(row,x) for row in latent]).astype('float32')
    initial_probs=predict(tf.convert_to_tensor(z)).numpy()
    initial_labels=np.argmax(initial_probs,axis=1)
    active=np.asarray([(np.abs(row-x).sum()<=feasibility.tau+1e-8 and label==base)
                       for row,label in zip(z,initial_labels)],dtype=bool)
    found=[]
    initial_flips=np.flatnonzero(~active)
    for i in initial_flips:
        if initial_labels[i]!=base and feasibility.valid(z[i],x):
            found.append(z[i].copy())
    for iteration in range(iterations):
        ids=np.flatnonzero(active)
        if not len(ids):break
        current=tf.convert_to_tensor(z[ids])
        current_targets=targets[ids].copy()
        current_probs=predict(current).numpy()
        if target_strategy=='least_dynamic':current_targets=np.argmin(current_probs,axis=1).astype(np.int32)
        elif target_strategy=='dynamic_second':current_targets=np.argsort(current_probs,axis=1)[:,-2].astype(np.int32)
        _current_probs,grad=gradient(current,tf.convert_to_tensor(np.full(len(ids),base,dtype=np.int32)),
                        tf.convert_to_tensor(current_targets,dtype=tf.int32))
        grads=grad.numpy(); updated=[]; moved=[]
        for local,row_index in enumerate(ids):
            score=np.abs(grads[local]); rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(row_index),iteration]))
            if selection_noise:score=score*(1+rng.uniform(-selection_noise,selection_noise,size=score.shape))
            k=max(1,min(int(top_k),len(score))); chosen=np.argpartition(score,-k)[-k:]
            direction=-np.sign(grads[local,chosen])
            if not np.any(direction):
                chosen=np.array([int(rng.integers(x.size))]); direction=np.array([rng.choice([-1.,1.])])
            alpha=float(step_size); candidate_z=None; candidate_latent=None
            for _backoff in range(12):
                trial_latent=latent[row_index].copy(); trial_latent[chosen]+=alpha*direction
                projected=feasibility.project(trial_latent,x)
                if np.abs(projected-x).sum()<=feasibility.tau+1e-8:
                    candidate_z=projected; candidate_latent=trial_latent; break
                alpha*=.5
            if candidate_z is None:
                active[row_index]=False; continue
            updated.append(candidate_z); moved.append((row_index,candidate_latent))
        if not updated:continue
        updated=np.asarray(updated,dtype='float32'); updated_ids=np.asarray([i for i,_ in moved])
        for row_index,candidate_latent in moved:
            latent[row_index]=candidate_latent
        z[updated_ids]=updated
        flipped=np.argmax(predict(tf.convert_to_tensor(updated)).numpy(),axis=1)!=base
        for row_index,is_flipped in zip(updated_ids,flipped):
            if is_flipped:
                active[row_index]=False
                candidate=z[row_index]
                if feasibility.valid(candidate,x) and not any(np.allclose(candidate,old,atol=1e-7) for old in found):
                    found.append(candidate.copy())
    return found

def calibrate_attempt_budgets(model,xval,yval,train_counts,target_counts,feasibility,
                              classes,calibration_restarts=4,max_attempts=64,
                              iterations=100,step_size=.01,seed=42):
    """Estimate per-class restart yield on validation rows, then size only from targets."""
    budgets={}; rng=np.random.default_rng(seed)
    for cls in range(classes):
        deficit=max(0,int(target_counts[cls])-int(train_counts[cls]))
        if not deficit: budgets[str(cls)]=0; continue
        ids=np.flatnonzero(np.asarray(yval)==cls)
        if not len(ids): budgets[str(cls)]=max_attempts; continue
        pick=rng.choice(ids,size=min(2,len(ids)),replace=False)
        successes=0
        for j,index in enumerate(pick):
            successes+=len(generate_counterfactuals(model,xval[index],feasibility,
                count=calibration_restarts,iterations=iterations,step_size=step_size,seed=seed+j*1000))
        rate=successes/(len(pick)*calibration_restarts)
        budgets[str(cls)]=max_attempts if rate<=0 else min(max_attempts,max(1,int(np.ceil(deficit/(int(train_counts[cls])*rate)))))
    return budgets
