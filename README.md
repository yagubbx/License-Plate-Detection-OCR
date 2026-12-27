# License Plate Detection & OCR

A Python pipeline for reading Azerbaijani license plates in photos and video. It locates each plate, straightens the crop and checks the recognized text against the local `00-XX-000` format.

[Quick start](start.md) · [Test report](reports/report.md) · [Failure examples](reports/report.md#failure-examples) · [Model source](models/README.md)

## From image to text

| Stage | Method |
| --- | --- |
| Detection | YOLOv8 proposes plate locations, including multiple plates per image. |
| Preprocessing | OpenCV adds padding and corrects the angle of each crop. |
| Recognition | EasyOCR reads the text. Position-specific rules resolve common letter and digit mix-ups. |

The [pipeline](plate_pipeline/pipeline.py) returns the original OCR output alongside the cleaned text, bounding box and confidence scores.

## Read a plate

Follow the [setup guide](start.md) to install the dependencies. The repository includes detector weights and sample images. EasyOCR downloads its models on first use.

```python
from plate_pipeline import PlatePipeline

reader = PlatePipeline()
for plate in reader("data/images/car_1.png"):
    print(plate["display_text"], plate["format_valid"])
```

## Where errors occur

I evaluated 24 held-out images from a collection of 58 photos. Detection reached **90.0% recall** at an IoU threshold of 0.5. Both OCR engines received the same detection boxes.

| OCR engine | Exact matches on 25 readable plates | Character error rate |
| --- | ---: | ---: |
| EasyOCR (default) | 19/25 | 9.14% |
| Tesseract (optional) | 12/25 | 36.00% |

A plate can pass the format check and still contain a wrong digit. In one [test example](reports/report.md#car_15png), OCR read a 4 as Z, and the correction rule converted Z to 2. Keeping both outputs makes this error easier to trace.

The evaluation includes readable background plates. Two-line recognition was checked on three synthetic crops and still needs testing on real two-line plates.

[Run the evaluation](evaluate.py) · [Compare detection speed across resolutions](https://github.com/yagubbx/Detector-Speed-Benchmark)

Code is licensed under [AGPL-3.0](LICENSE). Photos retain their original rights.
