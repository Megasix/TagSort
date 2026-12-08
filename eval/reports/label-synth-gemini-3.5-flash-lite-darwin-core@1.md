# Label transcription: label-synth

Provider `gemini:gemini-3.5-flash-lite`, prompt `darwin-core@1`, 25 photos.

| | Value |
| --- | --- |
| Photos with no mistake | 16 of 25 |
| Precision (right values among those returned) | 93.8 % |
| Recall (right values among those on the labels) | 96.8 % |
| False positives (terms the label does not support) | 10 |
| Wrong values | 4 |
| Missed terms | 3 |
| Failed answers | 0 |
| Tokens in / out | 48900 / 13373 |

## By term

| Term | Correct | Wrong | False positive | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scientificName | 20 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| scientificNameAuthorship | 13 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| family | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| identificationQualifier | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| identifiedBy | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| dateIdentified | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| recordedBy | 21 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| recordNumber | 5 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| eventDate | 20 | 1 | 0 | 0 | 95.2 % | 95.2 % |
| verbatimEventDate | 21 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| country | 21 | 0 | 3 | 0 | 87.5 % | 100.0 % |
| countryCode | 21 | 0 | 3 | 0 | 87.5 % | 100.0 % |
| stateProvince | 21 | 0 | 3 | 0 | 87.5 % | 100.0 % |
| county | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| locality | 15 | 1 | 0 | 3 | 93.8 % | 78.9 % |
| verbatimLocality | 8 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| decimalLatitude | 2 | 1 | 0 | 0 | 66.7 % | 66.7 % |
| decimalLongitude | 2 | 1 | 0 | 0 | 66.7 % | 66.7 % |
| verbatimCoordinates | 3 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| geodeticDatum | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| minimumElevationInMeters | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| maximumElevationInMeters | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| verbatimElevation | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| habitat | 2 | 0 | 1 | 0 | 66.7 % | 100.0 % |
| lifeStage | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| sex | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| individualCount | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| preparations | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |

## Mistakes

- `ambiguous-date.jpg` (03/04: day and month cannot be told apart):
  - wrong eventDate = '1987-03-04' (expected None)
- `utm-not-converted.jpg` (UTM: verbatim only, no guessed conversion):
  - missed locality (expected 'Example Township')
  - wrong decimalLatitude = '45.24434' (expected None)
  - wrong decimalLongitude = '-67.58406' (expected None)
- `juveniles-count.jpg` (count, life stage, preparation):
  - missed locality (expected 'Example Pond')
- `handwritten-french.jpg` (French label, habitat kept in French):
  - wrong locality = 'Rivière Example, rive sablonneuse' (expected 'Rivière Example')
- `scale-card-sparse-label.jpg` (only a name on the label; the scale card's province and museum must stay out):
  - false positive country = 'Canada'
  - false positive countryCode = 'CA'
  - false positive stateProvince = 'Saskatchewan'
- `date-range.jpg` (a range of days; the trap is a method, not a habitat):
  - false positive habitat = 'Malaise trap'
- `family-written.jpg` (family written on the label):
  - missed locality (expected 'Example Fen')
- `tag-and-scale-card.jpg` (the tag and a scale card only):
  - false positive country = 'Canada'
  - false positive countryCode = 'CA'
  - false positive stateProvince = 'Saskatchewan'
- `number-only-label.jpg` (an old number alone: no other term):
  - false positive country = 'Canada'
  - false positive countryCode = 'CA'
  - false positive stateProvince = 'Saskatchewan'
