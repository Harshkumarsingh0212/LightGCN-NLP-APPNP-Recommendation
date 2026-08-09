import sys, os
os.chdir('/kaggle/working/LightGCN-PyTorch/code')
sys.path.insert(0, '/kaggle/working/LightGCN-PyTorch/code')

import world
world.tensorboard = False
import numpy as np

user_emb = np.load('/kaggle/working/LightGCN-PyTorch/user_embeddings_64_scaled.npy').astype(np.float32)
item_emb = np.load('/kaggle/working/LightGCN-PyTorch/item_embeddings_64_scaled.npy').astype(np.float32)

world.config['user_emb'] = user_emb
world.config['item_emb'] = item_emb
world.config['pretrain'] = 1
world.config['bpr_batch_size'] = 4096
world.config['multicore'] = 1

import register, Procedure, torch, utils

Recmodel = register.MODELS[world.model_name](world.config, register.dataset)
Recmodel = Recmodel.to(world.device)
bpr = utils.BPRLoss(Recmodel, world.config)

CKPT_DIR = '/kaggle/working/LightGCN-PyTorch/code/checkpoints'
os.makedirs(CKPT_DIR, exist_ok=True)
CKPT = os.path.join(
    CKPT_DIR,
    f"lgn-nlp-appnp-{world.dataset}-{world.config['lightGCN_n_layers']}"
    f"-{world.config['latent_dim_rec']}.pth.tar"
)

best_recall = 0
for epoch in range(world.TRAIN_epochs):
    output_info = Procedure.BPR_train_original(register.dataset, Recmodel, bpr, epoch, neg_k=1, w=None)
    print(f"EPOCH[{epoch+1}/{world.TRAIN_epochs}] {output_info}")
    if (epoch + 1) % 10 == 0:
        results = Procedure.Test(register.dataset, Recmodel, epoch, w=None, multicore=world.config["multicore"])
        print(f"[TEST] {results}")
        if results["recall"][0] > best_recall:
            best_recall = results["recall"][0]
            torch.save(Recmodel.state_dict(), CKPT)
            print(f"[SAVED] Best recall: {best_recall:.4f} -> {CKPT}")

print(f"Final best Recall@20: {best_recall:.4f}")
print(f"Best checkpoint: {CKPT}")
print("NOTE: /kaggle/working is wiped when the session ends. Download the "
      "checkpoint, or commit a version, before closing the tab.")
