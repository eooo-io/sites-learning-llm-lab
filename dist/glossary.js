// Each group follows a stage of the language-model pipeline.
const groups=[
 ['Text and datasets','tokenize',`
Corpus|The collection of text used for a task. Changing which sources appear, or how often, changes the patterns available to learn.
Token|One unit in a model’s input or output. A token may cover a word, part of a word, punctuation, or bytes.
Tokenizer|The procedure that turns text into token IDs. Its vocabulary and splitting rules must match the model.
Vocabulary|The set of token types the model can represent. A typical language-model output has one score per vocabulary entry.
Token ID|An integer indexing a vocabulary entry. Neighboring IDs need not have related meanings.
Subword tokenization|A way to build words from reusable pieces so unfamiliar spellings can share pieces with familiar words.
Byte-pair encoding (BPE)|A vocabulary-building procedure that repeatedly merges frequent adjacent pairs. Its learned merges help determine how new text is split.
Special token|A reserved token with a structural role, such as beginning a sequence, padding a batch, or ending generation.
Sequence|An ordered list of tokens. Reordering tokens changes which earlier positions a causal model can use.
Training set|Examples used to update parameters. Repeated samples can influence the result more than rare samples.
Validation set|Held-out examples used during development to compare configurations, track generalization, or decide when to stop.
Test set|Examples reserved for final evaluation. Repeatedly tuning against them makes their scores less independent.
Data leakage|Information from evaluation examples reaching training or model selection in a way that inflates measured performance.
`],
 ['Building a prediction task','pairs',`
Language model|A model assigning probabilities to token sequences. A causal language model builds a sequence one next-token distribution at a time.
Bigram model|A model whose next-token distribution depends on the preceding token. In the bigram experiments, every occurrence of “gate” would use the same row of scores.
Context|The preceding information available to a prediction. In the attention lab, clicking a word sets the right edge of the visible context.
Context window|The maximum span of tokens a model can process together. It limits which positions can contribute directly to a prediction.
Target (label)|The answer used to score a prediction. For next-token training, the text supplies its own targets.
Self-supervised learning|Learning from a target derived from the data itself, such as the next token in an existing sentence.
Teacher forcing|Using the actual preceding tokens from the example when predicting each training target. At generation time, sampled tokens become future inputs.
Causal language modeling|Training a model to predict each next token using only tokens already visible at that position.
`],
 ['Inside a transformer','attention',`
Scalar, vector and matrix|A scalar is one number, a vector is an ordered list, and a matrix is a table of numbers. Multiplying a vector by a matrix can transform it into a new representation.
Tensor|An array with one or more axes, or a scalar with no axes. An activation tensor might have axes for batch, token position, and hidden features.
Embedding|A learned vector associated with a discrete item such as a token ID. It gives the model numeric features it can combine and transform.
Parameter (weight)|A stored number adjusted by training. The same learned parameters are reused across examples at inference.
Activation|An intermediate value computed for a particular input, such as the query vector at the selected word.
Hidden state|The current vector representation at a token position. Successive layers refine it using context and learned transformations.
Positional information|A signal that lets a model distinguish token order or distance. Examples include position embeddings, rotary encodings, and relative score biases.
Projection|A learned linear transformation. Separate projections can turn a hidden state into a query, key, or value.
Self-attention|An operation that forms each position’s context vector by combining value vectors from eligible positions using input-dependent weights.
Query (Q)|A vector from the position gathering information. It is compared with each eligible key to calculate attention scores.
Key (K)|A vector that participates in matching a source position to a query. A high match can give that position more influence in the mixture.
Value (V)|The vector contributed by a source position. Replacing a word can change what it contributes even when its attention weight stays similar.
Dot product|The sum of pairwise products of two vectors’ components. Attention uses it as a query–key compatibility score.
Scaled dot-product attention|Compare each query with keys, divide the dot products by the square root of the key dimension, apply any mask or bias, then softmax and mix the values.
Causal mask|A rule that prevents a position from attending to future tokens. Text after the selected word cannot change its next-token forecast in this lab.
Attention weight|A normalized coefficient multiplying one visible value vector. The coefficients sum to one for a query and head. They describe mixing within that head.
Attention head|One set of query, key, and value computations. The attention experiment uses one head so its weights and output can be inspected together.
Multi-head attention|Several heads form different mixtures in parallel. Their outputs are combined and projected back into the model’s hidden representation.
Feed-forward network (MLP)|A learned nonlinear transformation applied separately to each position after information has been mixed across positions.
Activation function|A nonlinear operation such as GELU or SiLU. It enables a network to learn transformations beyond a single linear map.
Residual connection|An addition that carries a block’s input forward alongside its computed update. This gives information and gradients a direct path through many blocks.
Normalization|Rescaling features to control numerical scale. LayerNorm and RMSNorm are common forms inside transformers.
Transformer block|A repeated unit combining attention, a feed-forward network, residual connections, and normalization. Many blocks build progressively richer representations.
Unembedding (output head)|The projection that maps a final hidden state to a score for each candidate output token.
`],
 ['Learning and evaluation','train',`
Pretraining|The initial large-scale learning stage. For a causal language model the usual objective is to predict the next token across a broad corpus.
Forward pass|The computation from input tokens through the model to predictions and, during training, a loss.
Logit|An unnormalized score for a candidate. Only differences between logits matter when turning them into a probability distribution with softmax.
Softmax|Exponentiate scores and divide each result by their sum. This yields positive probabilities that sum to one.
Cross-entropy loss|For one observed next token, minus the natural logarithm of the probability assigned to it. Giving the correct token 0.8 probability costs less than giving it 0.1.
Nat|A unit of information when logarithms use base e. A five-way uniform prediction has a next-token loss of ln(5), about 1.61 nats.
Perplexity|The exponential of mean token loss measured in nats. Compare it across runs using the same tokenizer and evaluation data.
Gradient|The derivatives of loss with respect to the parameters. They indicate how small parameter changes would affect loss locally.
Backpropagation|The chain rule applied backward through the forward computation to calculate gradients efficiently.
Gradient descent|An update that moves parameters against the loss gradient. The learning rate controls the step size.
Optimizer|The rule that turns gradients into parameter updates. Adam uses moving estimates of gradients and their squared magnitudes.
Learning rate|A multiplier controlling update size. Tiny values can slow progress and excessive values can destabilize learning.
Batch|A collection of examples or token positions processed together to estimate a gradient.
Step|One optimizer update. A run may take many steps during one pass through its data.
Epoch|One pass over the training set. In the tiny bigram lab one full-batch update completes an epoch.
Hyperparameter|A setting chosen outside ordinary weight updates, such as learning rate, batch size, or regularization strength.
Generalization|How well patterns learned from practice examples carry over to fresh examples drawn from the task of interest.
Overfitting|Fitting quirks of the training sample so closely that held-out performance suffers. Watch for the two loss curves to diverge.
Underfitting|Failing to capture useful patterns even on the training set. Insufficient capacity, optimization, or training time can contribute.
Regularization|A training choice that discourages overly specialized fits. Its benefit is evaluated on held-out data.
L2 penalty|A cost proportional to the sum of squared parameter values. In the bigram lab it pulls scores toward zero and can soften extreme predictions.
Early stopping|Choosing a checkpoint using validation performance before additional training degrades generalization.
Checkpoint|Saved model parameters at a particular training step. A resumable checkpoint may also include optimizer and training state.
Fine-tuning|Continuing training from existing weights on data chosen for a narrower behavior or task.
Supervised fine-tuning (SFT)|Fine-tuning on examples of desired outputs, such as prompt–response pairs, to encourage the model to produce similar responses.
Preference optimization|Post-training using comparisons between responses to encourage preferred behavior. Methods include DPO and reward-based approaches such as RLHF.
`],
 ['Inference and generation','generate',`
Inference|Running an existing model on inputs with its parameters fixed. Editing an earlier token changes activations and predictions without retraining.
Prompt|The sequence supplied to start or steer inference. It may include instructions, conversation history, or examples.
Prefill|Processing the prompt to establish its contextual representations and compute the distribution for the first generated token.
Autoregressive decoding|Repeatedly choose one next token, append it to the context, and compute the next distribution.
KV cache|Stored keys and values from prior positions that a decoder can reuse as it generates. This saves computation and consumes memory.
Greedy decoding|Always choose the token with the highest current probability. This local choice does not guarantee the most probable entire sequence.
Sampling|Drawing a token according to its probability. Repeated generations from the same prompt can differ.
Temperature|A positive divisor applied to logits before softmax. Lower values concentrate probability on higher scores and higher values flatten the distribution.
Top-k sampling|Keep the k highest-scoring candidates, renormalize their probabilities, and sample among them.
Top-p (nucleus) sampling|Keep the smallest highest-probability set whose cumulative mass reaches p, then renormalize and sample.
EOS (end-of-sequence)|A token that can tell a decoder to finish. Generation may also stop at a length limit or another stopping condition.
`]
];
const search=document.getElementById('search'),topic=document.getElementById('topic');
groups.forEach(([name])=>topic.add(new Option(name,name)));
function show(){
 const q=search.value.trim().toLowerCase();let total=0;
 const html=groups.filter(([name])=>!topic.value||name===topic.value).map(([name,link,data])=>{
 const rows=data.trim().split('\n').map(line=>line.split('|')).filter(pair=>pair.join(' ').toLowerCase().includes(q));
 if(!rows.length)return '';
 total+=rows.length;
 return '<section class="dictgroup"><h2>'+name+'</h2><a href="./#'+link+'">Open the '+link+' experiment</a><dl>'+rows.map(([term,def])=>'<div class="entry"><dt>'+term+'</dt><dd>'+def+'</dd></div>').join('')+'</dl></section>';
 }).join('');
 document.getElementById('entries').innerHTML=html;
 document.getElementById('count').textContent=total?total+' matching '+(total===1?'entry':'entries'):'No matching entries. Try another term or choose All topics.';
}
search.oninput=topic.onchange=show;show();
document.getElementById('mode').onclick=e=>e.currentTarget.setAttribute('aria-pressed',String(document.documentElement.classList.toggle('dark')));
