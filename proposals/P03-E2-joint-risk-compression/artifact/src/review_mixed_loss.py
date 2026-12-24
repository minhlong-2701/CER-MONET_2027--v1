"""Fixed observed-target weight; endpoint arithmetic matches the archived arms."""
def blended_target(alpha,teacher,observed):
    assert alpha in [0.,.25,.5,.75,1.]
    if alpha==0.:return teacher
    if alpha==1.:return observed
    return (1.-alpha)*teacher+alpha*observed
