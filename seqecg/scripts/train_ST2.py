# your_train_script.py
from .train_studentTeacher import TrainCfg, KDWeights, train_teacher, distill_student
from models.StudentTeacherModel import TeacherAgePredictor, StudentAgePredictor
from datasets.single_ecg_age_dataset import SingleECGDataset, ecg_collate_fn
from torch.utils.data import random_split, DataLoader
import torch

mean_age= 56.646779586449625 #61.21
std_age=13.226902511089573 # 16.30
val_split = 0.2
batch_size=8
num_workers = 8


file_paths = [line.strip() for line in open("healthy_mrns.txt") if line.strip()]
# 1) get your dataloaders that yield {"ecg":[B,5000,12], "age":[B,1], ...}
#train_loader, val_loader = build_your_loaders(...)
dataset = SingleECGDataset(file_paths, mean_age=mean_age, std_age=std_age)
val_size = int(len(dataset) * val_split)
train_size = len(dataset) - val_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=ecg_collate_fn)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=ecg_collate_fn)

# 2) Train teacher (once)
teacher = TeacherAgePredictor()
teacher.set_age_stats(mean_age=56.65, std_age=13.23)  # optional
train_teacher(teacher, train_loader, val_loader, cfg=TrainCfg(epochs=10, ckpt_dir="./ckpts"))

# 3) Freeze + distill student
for p in teacher.parameters(): p.requires_grad_(False)
student = StudentAgePredictor()
distill_student(
    teacher, student,
    train_loader, val_loader,
    cfg=TrainCfg(epochs=12, ckpt_dir="./ckpts", ckpt_name="student_best.pt"),
    kd_w=KDWeights(sup=1.0, kd=1.0, feat=0.1)
)

# 4) Save final student (deploy this)
torch.save({"model": student.state_dict()}, "./ckpts/student_final.pt")
