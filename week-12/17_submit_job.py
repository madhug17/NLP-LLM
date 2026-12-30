from importlib import import_module
worker = import_module("16_background_worker")
# Submit background task
task = worker.process_document.delay("ramayana.pdf")
print("Job submitted!")
print("Job ID:", task.id)
print("Task Status:", task.status)