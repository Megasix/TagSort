# Label transcription: label-synth

Provider `gemini:gemini-3.5-flash-lite`, prompt `darwin-core@3`, 25 photos.

| | Value |
| --- | --- |
| Photos with no mistake | 24 of 25 |
| Precision (right values among those returned) | 99.5 % |
| Recall (right values among those on the labels) | 99.5 % |
| False positives (terms the label does not support) | 0 |
| Wrong values | 1 |
| Missed terms | 0 |
| Failed answers | 0 |
| Tokens in / out | 84350 / 12184 |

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
| eventDate | 21 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| verbatimEventDate | 21 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| country | 20 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| countryCode | 20 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| stateProvince | 21 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| county | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| municipality | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| locality | 18 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| verbatimLocality | 6 | 1 | 0 | 0 | 85.7 % | 85.7 % |
| decimalLatitude | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| decimalLongitude | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| verbatimCoordinates | 3 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| geodeticDatum | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| minimumElevationInMeters | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| maximumElevationInMeters | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| verbatimElevation | 2 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| habitat | 4 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| lifeStage | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| sex | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| individualCount | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |
| preparations | 1 | 0 | 0 | 0 | 100.0 % | 100.0 % |

## Mistakes

- `herbarium-header.jpg` (header names the herbarium: no institutionCode from a name):
  - wrong verbatimLocality = 'Example Harbour' (expected None)
