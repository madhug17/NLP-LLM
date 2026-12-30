from importlib import import_module
worker = import_module("16_background_worker")
job_id = input("Enter Job ID: ").strip()
task = worker.app.AsyncResult(job_id)
print("Task Status:", task.status)
if task.successful():
    print("Result:", task.result)

elif task.failed():
    print("Error:", task.result)

else:
    print("Task is still waiting or processing.")