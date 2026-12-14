# Evaluation notes

COCO val2017 tuning split, 100 images, 611 labelled objects, YOLOv8n general model, IoU 0.50.
Best confidence threshold 0.25: precision 0.7714, recall 0.5303, F1 0.6285.
Threshold 0.10: precision 0.5398, recall 0.6219, F1 0.5779. Threshold 0.50: precision 0.9078, recall 0.4190, F1 0.5733.
So the default 0.25 was already the best F1 on this split. Recall is the weak side, the nano model misses about half the objects.
Pothole held-out evaluation still pending labelled photos. Historical pothole validation mAP50 0.689.
Notebook: https://colab.research.google.com/drive/1vptw4At7Nj0wH3ZXKN1A7nItGWgKqklz
