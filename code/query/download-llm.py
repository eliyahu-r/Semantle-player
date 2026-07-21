from transformers import T5Tokenizer, T5ForConditionalGeneration

model_name = "allenai/tk-instruct-small-def-pos"
local_path = "../../code/query/model2/"

tokenizer = T5Tokenizer.from_pretrained(model_name)
tokenizer.save_pretrained(local_path)
model = T5ForConditionalGeneration.from_pretrained(model_name)
model.save_pretrained(local_path)
