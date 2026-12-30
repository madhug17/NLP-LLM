"""
So the celery will pick and queue and finish the work man 
"""
import time
from celery import Celery
# 1. CELERY CONNECTION
app = Celery(
    "background_worker",
    broker="redis://localhost:6379/0", # Redis stores the pending tasks.
    backend="redis://localhost:6379/1" # Redis stores task results and status.
)
@app.task(bind=True,max_retries = 3)# Converts the function into a Celery task.
def process_document(self,filename):
    try:
        print(f"Processing {filename}...")
        if self.request.retries < 2:
            raise Exception("Temporary processing error")
        time.sleep(10)
        return f"{filename} processed Successfully"
    except Exception as e:
        print(f"Retrying... Attempt {self.request.retries + 1}")
        raise self.retry(exec=e,countdown=5)
