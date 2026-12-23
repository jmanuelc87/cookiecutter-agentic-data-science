{% set output = cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% if output == "text" %}
Metric = Literal["chrf", {% if pair == "A2T" %}"wer", "cer", {% endif %}"exact_match", "concept_accuracy"]
{% elif pair == "I2I" %}
Metric = Literal["mae", "psnr", "ssim", "human_review", "concept_accuracy"]
# These compare input and output position by position.
ALIGNED_METRICS = ("mae", "psnr", "ssim")
{% elif pair == "A2A" %}
Metric = Literal["logmel_distance", "si_sdr", "human_review", "concept_accuracy"]
# These compare input and output position by position.
ALIGNED_METRICS = ("logmel_distance", "si_sdr")
{% else %}
Metric = Literal["human_review", "concept_accuracy"]
{% endif %}
