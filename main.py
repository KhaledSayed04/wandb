import os
import wandb
import torch
import psutil
import shutil
import platform
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login as hf_login

# تحقق من وجود المفاتيح
assert "WANDB_API_KEY" in os.environ, "WANDB_API_KEY not found!"
assert "HUGGINGFACE_TOKEN" in os.environ, "HUGGINGFACE_TOKEN not found!"

# تسجيل الدخول
wandb.login()
hf_login(token=os.environ["HUGGINGFACE_TOKEN"])
run = wandb.init(project="gpu-test", job_type="system-check")

# جمع معلومات النظام
def get_gpu_info():
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "gpu_name": props.name,
            "vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
            "cuda_version": torch.version.cuda,
            "gpu_cores": props.multi_processor_count
        }
    return {"gpu": "No GPU available"}

def get_cpu_info():
    return {
        "cpu": platform.processor(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "cpu_freq_mhz": psutil.cpu_freq().max
    }

def get_memory_info():
    mem = psutil.virtual_memory()
    return {
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "ram_available_gb": round(mem.available / (1024 ** 3), 2)
    }

def get_disk_info():
    total, used, free = shutil.disk_usage("/")
    return {
        "disk_total_gb": round(total / (1024 ** 3), 2),
        "disk_used_gb": round(used / (1024 ** 3), 2),
        "disk_free_gb": round(free / (1024 ** 3), 2)
    }

def get_os_info():
    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "python_version": platform.python_version()
    }

# تسجيل المعلومات
system_info = {
    **get_os_info(),
    **get_cpu_info(),
    **get_memory_info(),
    **get_disk_info(),
    **get_gpu_info()
}
wandb.log(system_info)

# حفظ كـ Artifact
with open("system_info.json", "w") as f:
    json.dump(system_info, f, indent=2)

artifact = wandb.Artifact("system-info", type="report")
artifact.add_file("system_info.json")
run.log_artifact(artifact)

# اختبار نموذج صغير
model_name = "sshleifer/tiny-gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to("cuda" if torch.cuda.is_available() else "cpu")

inputs = tokenizer("Hello, how are you?", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=20)
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

wandb.log({"generated_text": generated_text})
print("✅ Generated:", generated_text)

run.finish()

