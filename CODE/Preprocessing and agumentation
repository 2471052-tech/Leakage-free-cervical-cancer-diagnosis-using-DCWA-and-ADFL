import albumentations as A
from albumentations.pytorch import ToTensorV2
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

eval_tf  = A.Compose([A.Resize(IMG, IMG, interpolation=cv2.INTER_AREA), A.Normalize(MEAN, STD), ToTensorV2()])
train_tf = A.Compose([A.Resize(IMG, IMG, interpolation=cv2.INTER_AREA),
                      A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                      A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
                      A.ColorJitter(0.1, 0.1, 0.1, 0.02, p=0.3),
                      A.Normalize(MEAN, STD), ToTensorV2()])

class CellDS(Dataset):
    def __init__(self, df, root, tf): self.df, self.root, self.tf = df.reset_index(drop=True), Path(root), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.cvtColor(cv2.imread(str(self.root / r['path'])), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)['image'], int(r['label'])

def seed_worker(_):
    s = torch.initial_seed() % 2**32; np.random.seed(s); random.seed(s)

def make_loader(d, root, train=False):
    g = torch.Generator(); g.manual_seed(SEED)
    return DataLoader(CellDS(d, root, train_tf if train else eval_tf), batch_size=BATCH, shuffle=train,
                      num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g)

train_loader, val_loader = make_loader(train_df, DATA, True), make_loader(val_df, DATA)
