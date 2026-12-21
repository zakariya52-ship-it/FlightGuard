C := spark-tp
SUBMIT := docker exec $(C) spark-submit --master local[4] --driver-memory 3g
YEAR ?= 2008
MONTH ?= 12

.PHONY: ingest train predict all clean-tmp

ingest:
	$(SUBMIT) /scripts/tp01_pipeline.py --only-ingest

train:
	$(SUBMIT) /scripts/tp01_pipeline.py --train-years 2005 2006 2007 --test-year 2008 --sample 0.02 --min-auc 0.60 --model-dir /models/tp01

predict:
	$(SUBMIT) /scripts/tp01_predict.py --input /data/flights/parquet --year $(YEAR) --month $(MONTH) --model /models/tp01/latest --output /data/flights/predictions

all: train predict

clean-tmp:
	docker exec $(C) bash -c 'rm -rf /data/tmp/spark/* /data/tmp/checkpoints/*'