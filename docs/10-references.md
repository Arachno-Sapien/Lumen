# 10 References

61 papers, standards and official sources behind the design. Authors, titles and years were pulled from the arXiv and Crossref records, or the publisher's own page, on 24 December 2026. Numbers match the citations in [docs/09](09-research-foundation.md). The same entries are in [references.bib](references.bib) for LaTeX, Zotero or Mendeley.

Before you submit: many arXiv papers here were later published at a conference or in a journal. Check whether your college wants the published version cited, and read each paper you cite in full. These notes were written from abstracts and records, not from full readings.

## Speech recognition and synthesis

<a id="ref-1"></a>
1. Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever. Robust Speech Recognition via Large-Scale Weak Supervision. arXiv:2212.04356, 2022. <https://arxiv.org/abs/2212.04356>
   Used for: Multilingual fallback. Its encoder works on fixed 30 s windows, which is why it was too slow for short commands (docs/08 D3).

<a id="ref-2"></a>
2. Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden. Moonshine: Speech Recognition for Live Transcription and Voice Commands. arXiv:2410.15608, 2024. <https://arxiv.org/abs/2410.15608>
   Used for: The default English recogniser. Trained on variable-length speech without zero-padding.

<a id="ref-3"></a>
3. Manjunath Kudlur, Evan King, James Wang, Pete Warden. Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications. arXiv:2602.12241, 2026. <https://arxiv.org/abs/2602.12241>
   Used for: Streaming successor. Planned way to cut speech-to-text time.

<a id="ref-4"></a>
4. Evan King, Adam Sabra, Manjunath Kudlur, James Wang, Pete Warden. Flavors of Moonshine: Tiny Specialized ASR Models for Edge Devices. arXiv:2509.02523, 2025. <https://arxiv.org/abs/2509.02523>
   Used for: Small single-language models. A possible route to better non-English support.

<a id="ref-5"></a>
5. Allison Koenecke, Anna Seo Gyeong Choi, Katelyn X. Mei, Hilke Schellmann, Mona Sloane. Careless Whisper: Speech-to-Text Hallucination Harms. arXiv:2402.08021, 2024. <https://arxiv.org/abs/2402.08021>
   Used for: About 1% of Whisper transcriptions contained invented text, more often with long non-speech stretches. A risk for the fallback path.

<a id="ref-6"></a>
6. Jaehyeon Kim, Jungil Kong, Juhee Son. Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech. arXiv:2106.06103, 2021. <https://arxiv.org/abs/2106.06103>
   Used for: The architecture behind Piper's voices.

<a id="ref-7"></a>
7. Yinghao Aaron Li, Cong Han, Vinay S. Raghavan, Gavin Mischler, Nima Mesgarani. StyleTTS 2: Towards Human-Level Text-to-Speech through Style Diffusion and Adversarial Training with Large Speech Language Models. arXiv:2306.07691, 2023. <https://arxiv.org/abs/2306.07691>
   Used for: The architecture family behind Kokoro, the optional voice.


## Conversation timing

<a id="ref-8"></a>
8. Tanya Stivers, N. J. Enfield, Penelope Brown, Christina Englert, Makoto Hayashi, Trine Heinemann et al. Universals and cultural variation in turn-taking in conversation. Proceedings of the National Academy of Sciences, vol. 106, no. 26, pp. 10587-10592, 2009. <https://doi.org/10.1073/pnas.0903616106>
   Used for: Ten languages all keep silence between turns short.

<a id="ref-9"></a>
9. Stephen C. Levinson, Francisco Torreira. Timing in turn-taking and its implications for processing models of language. Frontiers in Psychology, vol. 6, 2015. <https://doi.org/10.3389/fpsyg.2015.00731>
   Used for: Gaps between turns are around 200 ms.

<a id="ref-10"></a>
10. Gabriel Skantze. Turn-taking in Conversational Systems and Human-Robot Interaction: A Review. Computer Speech & Language, vol. 67, p. 101178, 2021. <https://doi.org/10.1016/j.csl.2020.101178>
   Used for: Review of turn-taking in spoken dialogue systems.

<a id="ref-11"></a>
11. Robert B. Miller. Response time in man-computer conversational transactions. Proceedings of the December 9-11, 1968, fall joint computer conference, part I on - AFIPS '68 (Fall, part I), p. 267, 1968. <https://doi.org/10.1145/1476589.1476628>
   Used for: Classic work on acceptable computer response times.


## Language models on small hardware

<a id="ref-12"></a>
12. Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng et al. Qwen3-VL Technical Report. arXiv:2511.21631, 2025. <https://arxiv.org/abs/2511.21631>
   Used for: The brain model.

<a id="ref-13"></a>
13. Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. arXiv:2210.17323, 2022. <https://arxiv.org/abs/2210.17323>
   Used for: Background on 4-bit weight quantization. (Lumen uses llama.cpp's Q4_K_M format, a different method.)

<a id="ref-14"></a>
14. Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. arXiv:2402.02750, 2024. <https://arxiv.org/abs/2402.02750>
   Used for: Background on KV-cache quantization. (Lumen uses Ollama's q8_0 cache, not KIVI itself.)

<a id="ref-15"></a>
15. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. arXiv:2205.14135, 2022. <https://arxiv.org/abs/2205.14135>
   Used for: The attention method enabled through Ollama.

<a id="ref-16"></a>
16. Brandon T. Willard, Rémi Louf. Efficient Guided Generation for Large Language Models. arXiv:2307.09702, 2023. <https://arxiv.org/abs/2307.09702>
   Used for: How output can be forced to follow a schema, the idea behind the router's JSON fallback.

<a id="ref-17"></a>
17. Lutfi Eren Erdogan, Nicholas Lee, Siddharth Jha, Sehoon Kim, Ryan Tabrizi, Suhong Moon et al. TinyAgent: Function Calling at the Edge. arXiv:2409.00608, 2024. <https://arxiv.org/abs/2409.00608>
   Used for: Small models become good at tool calls after task-specific fine-tuning. An alternative to the rule router.

<a id="ref-18"></a>
18. Ishan Kavathekar, Raghav Donakanti, Ponnurangam Kumaraguru, Karthik Vaidhyanathan. Small Models, Big Tasks: An Exploratory Empirical Study on Small Language Models for Function Calling. arXiv:2504.19277, 2025. <https://arxiv.org/abs/2504.19277>
   Used for: Study of small language models on function calling.

<a id="ref-19"></a>
19. S. G. Patil, H. Mao, F. Yan, C. C.-J. Ji, V. Suresh, I. Stoica, J. E. Gonzalez. The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models. Proc. 42nd International Conference on Machine Learning, PMLR 267, pp. 48371-48392, 2025. <https://proceedings.mlr.press/v267/patil25a.html>
   Used for: Standard benchmark for function calling.


## Vision

<a id="ref-20"></a>
20. Tsung-Yi Lin, Michael Maire, Serge Belongie, Lubomir Bourdev, Ross Girshick, James Hays et al. Microsoft COCO: Common Objects in Context. arXiv:1405.0312, 2014. <https://arxiv.org/abs/1405.0312>
   Used for: The dataset that defines the detector's 80 classes.

<a id="ref-21"></a>
21. Isaac Robinson, Peter Robicheaux, Matvei Popov, Deva Ramanan, Neehar Peri. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. arXiv:2511.09554, 2025. <https://arxiv.org/abs/2511.09554>
   Used for: The planned detector.

<a id="ref-22"></a>
22. Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193, 2023. <https://arxiv.org/abs/2304.07193>
   Used for: Embeddings for teach mode.

<a id="ref-23"></a>
23. Jake Snell, Kevin Swersky, Richard S. Zemel. Prototypical Networks for Few-shot Learning. arXiv:1703.05175, 2017. <https://arxiv.org/abs/1703.05175>
   Used for: Classifying by distance to a few examples, the principle behind teach mode.

<a id="ref-24"></a>
24. Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang et al. Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection. arXiv:2303.05499, 2023. <https://arxiv.org/abs/2303.05499>
   Used for: Auto-labelling for stage B.

<a id="ref-25"></a>
25. Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, Tengyu Ma et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024. <https://arxiv.org/abs/2408.00714>
   Used for: Mask refinement for stage B.

<a id="ref-26"></a>
26. Yuning Du, Chenxia Li, Ruoyu Guo, Xiaoting Yin, Weiwei Liu, Jun Zhou et al. PP-OCR: A Practical Ultra Lightweight OCR System. arXiv:2009.09941, 2020. <https://arxiv.org/abs/2009.09941>
   Used for: The OCR models RapidOCR is built on.

<a id="ref-27"></a>
27. Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Wayne Xin Zhao, Ji-Rong Wen. Evaluating Object Hallucination in Large Vision-Language Models. arXiv:2305.10355, 2023. <https://arxiv.org/abs/2305.10355>
   Used for: Shows vision-language models describe objects that aren't there, and how to test for it.

<a id="ref-28"></a>
28. Anna Rohrbach, Lisa Anne Hendricks, Kaylee Burns, Trevor Darrell, Kate Saenko. Object Hallucination in Image Captioning. arXiv:1809.02156, 2018. <https://arxiv.org/abs/1809.02156>
   Used for: Earlier hallucination metric for captions.

<a id="ref-29"></a>
29. Aravindh Mahendran, Andrea Vedaldi. Understanding Deep Image Representations by Inverting Them. arXiv:1412.0035, 2014. <https://arxiv.org/abs/1412.0035>
   Used for: Images can be partly reconstructed from feature representations.

<a id="ref-30"></a>
30. Alexey Dosovitskiy, Thomas Brox. Inverting Visual Representations with Convolutional Networks. arXiv:1506.02753, 2015. <https://arxiv.org/abs/1506.02753>
   Used for: Same finding using a trained decoder network.


## Accessibility and need

<a id="ref-31"></a>
31. World Health Organization. WHO launches first World report on vision. News release, 8 October, 2019. <https://www.who.int/news/item/08-10-2019-who-launches-first-world-report-on-vision>
   Used for: At least 2.2 billion people have a vision impairment or blindness.

<a id="ref-32"></a>
32. Rupert Bourne, Jaimie D Steinmetz, Seth Flaxman, Paul Svitil Briant, Hugh R Taylor, Serge Resnikoff et al. Trends in prevalence of blindness and distance and near vision impairment over 30 years: an analysis for the Global Burden of Disease Study. The Lancet Global Health, vol. 9, no. 2, pp. e130-e143, 2021. <https://doi.org/10.1016/S2214-109X%2820%2930425-3>
   Used for: Prevalence trends over 30 years.

<a id="ref-33"></a>
33. Jeffrey P. Bigham, Chandrika Jayant, Hanjie Ji, Greg Little, Andrew Miller, Robert C. Miller et al. VizWiz: nearly real-time answers to visual questions. Proceedings of the 23nd annual ACM symposium on User interface software and technology, pp. 333-342, 2010. <https://doi.org/10.1145/1866029.1866080>
   Used for: Blind users asking questions about photos, answered by remote people.

<a id="ref-34"></a>
34. Danna Gurari, Qing Li, Abigale J. Stangl, Anhong Guo, Chi Lin, Kristen Grauman et al. VizWiz Grand Challenge: Answering Visual Questions from Blind People. arXiv:1802.08218, 2018. <https://arxiv.org/abs/1802.08218>
   Used for: 31,000 real visual questions from blind people. Many photos are poor and many questions can't be answered.

<a id="ref-35"></a>
35. Ricardo E Gonzalez Penuela, Jazmin Collins, Cynthia Bennett, Shiri Azenkot. Investigating Use Cases of AI-Powered Scene Description Applications for Blind and Low Vision People. Proceedings of the CHI Conference on Human Factors in Computing Systems, pp. 1-21, 2024. <https://doi.org/10.1145/3613904.3642211>
   Used for: Two-week diary study, 16 participants. Mean trust in AI descriptions was 2.43 out of 4.

<a id="ref-36"></a>
36. Haley MacLeod, Cynthia L. Bennett, Meredith Ringel Morris, Edward Cutrell. Understanding Blind People's Experiences with Computer-Generated Captions of Social Media Images. Proceedings of the 2017 CHI Conference on Human Factors in Computing Systems, pp. 5988-5999, 2017. <https://doi.org/10.1145/3025453.3025814>
   Used for: Blind users tend to trust wrong captions. Wording that stresses possible error helps them doubt.

<a id="ref-37"></a>
37. Ruei-Che Chang, Yuxuan Liu, Anhong Guo. WorldScribe: Towards Context-Aware Live Visual Descriptions. Proceedings of the 37th Annual ACM Symposium on User Interface Software and Technology, pp. 1-18, 2024. <https://doi.org/10.1145/3654777.3676375>
   Used for: Live scene descriptions that adapt to context.

<a id="ref-38"></a>
38. Shruti Singh Baghel, Yash Pratap Singh Rathore, Sushovan Jena, Anurag Pradhan, Amit Shukla, Arnav Bhavsar et al. Towards Blind and Low-Vision Accessibility of Lightweight VLMs and Custom LLM-Evals. arXiv:2511.10615, 2025. <https://arxiv.org/abs/2511.10615>
   Used for: Tests 500M and 2.2B models for blind and low-vision use, on a phone.

<a id="ref-39"></a>
39. Rishabh Choudhary, Shreyansh Raj, Umesh Goyal, Shubh Kashyap, Shrestha Kumar, Sushovan Jena et al. Small yet Assistive: Spatially-Aware Post-Training for Low Vision. arXiv:2609.28757, 2026. <https://arxiv.org/abs/2609.28757>
   Used for: Post-training a small model for spatial detail and hazards.

<a id="ref-40"></a>
40. Hernisa Kacorri, Kris M. Kitani, Jeffrey P. Bigham, Chieko Asakawa. People with Visual Impairment Training Personal Object Recognizers: Feasibility and Challenges. Proceedings of the 2017 CHI Conference on Human Factors in Computing Systems, pp. 5839-5849, 2017. <https://doi.org/10.1145/3025453.3025899>
   Used for: Blind people can train personal object recognisers. Over 90% accuracy for some participants.

<a id="ref-41"></a>
41. Daniela Massiceti, Luisa Zintgraf, John Bronskill, Lida Theodorou, Matthew Tobias Harris, Edward Cutrell et al. ORBIT: A Real-World Few-Shot Dataset for Teachable Object Recognition. arXiv:2104.03841, 2021. <https://arxiv.org/abs/2104.03841>
   Used for: 3,822 videos of 486 objects recorded by blind and low-vision people. A ready benchmark for teach mode.

<a id="ref-42"></a>
42. Howe Yuan Zhu, Shayikh Nadim Hossain, Craig Jin, Avinash K. Singh, Minh Tran Duc Nguyen, Lil Deverell et al. An investigation into the effectiveness of using acoustic touch to assist people who are blind. PLOS ONE, vol. 18, no. 10, p. e0290431, 2023. <https://doi.org/10.1371/journal.pone.0290431>
   Used for: Compares audio guidance with spoken clock-face directions for reaching objects.

<a id="ref-43"></a>
43. Aditya Singh, Meet Anil Bhanushali, Jingwu Luo, Gang Luo, Shrinivas Pundlik. Assisting the blind to reach daily objects using smart glasses. Displays, vol. 93, p. 103390, 2026. <https://doi.org/10.1016/j.displa.2026.103390>
   Used for: Directional guidance beat general AI descriptions for reaching objects (5 blindfolded participants).

<a id="ref-44"></a>
44. Branislava Brestovački Svitlica, Aleksandra Radovanović, Ljubica Obrenov, Sanja Hromiš. Experiences of Visually Impaired Individuals in Self‐Administering Prescription Medications: A Cross‐Sectional Study. Journal of Advanced Nursing, vol. 82, no. 6, pp. 5980-5992, 2025. <https://doi.org/10.1111/jan.70223>
   Used for: 357 visually impaired adults: 60% need help recognising medicines, 74% with expiry dates.

<a id="ref-45"></a>
45. Théodora Merenda, Fanny Depasse, Stéphanie Patris. The impact of simulated visual impairment on medication use process: A study with healthy volunteers. Exploratory Research in Clinical and Social Pharmacy, vol. 18, p. 100581, 2025. <https://doi.org/10.1016/j.rcsop.2025.100581>
   Used for: With simulated moderate impairment, 81% couldn't read medicine names and doses.

<a id="ref-46"></a>
46. Anneliese Arnold, Stephanie Kolody, Aidan Comeau, Antonio Miguel Cruz. What does the literature say about the use of personal voice assistants in older adults? A scoping review. Disability and Rehabilitation: Assistive Technology, vol. 19, no. 1, pp. 100-111, 2022. <https://doi.org/10.1080/17483107.2022.2065369>
   Used for: Older adults mostly use voice assistants for reminders, information and weather. No study had tested health benefits.


## Privacy and security

<a id="ref-47"></a>
47. Taslima Akter, Bryan Dosono, Tousif Ahmed, Apu Kapadia, Bryan Semaan. "I am uncomfortable sharing what I can't see": Privacy Concerns of the Visually Impaired with Camera Based Assistive Applications. 29th USENIX Security Symposium, pp. 1929-1948, 2020. <https://www.usenix.org/conference/usenixsecurity20/presentation/akter>
   Used for: Survey of 155 visually impaired people on privacy when sharing camera images.

<a id="ref-48"></a>
48. Abigale Stangl, Kristina Shiroma, Bo Xie, Kenneth R. Fleischmann, Danna Gurari. Visual Content Considered Private by People Who are Blind. Proceedings of the 22nd International ACM SIGACCESS Conference on Computers and Accessibility, pp. 1-12, 2020. <https://doi.org/10.1145/3373625.3417014>
   Used for: What blind people consider private in images.

<a id="ref-49"></a>
49. Josephine Lau, Benjamin Zimmerman, Florian Schaub. Alexa, Are You Listening?: Privacy Perceptions, Concerns and Privacy-seeking Behaviors with Smart Speakers. Proceedings of the ACM on Human-Computer Interaction, vol. 2, no. CSCW, pp. 1-31, 2018. <https://doi.org/10.1145/3274371>
   Used for: Why people do or don't trust smart speakers.

<a id="ref-50"></a>
50. Nathan Malkin, Joe Deatrick, Allen Tong, Primal Wijesekera, Serge Egelman, David Wagner. Privacy Attitudes of Smart Speaker Users. Proceedings on Privacy Enhancing Technologies, vol. 2019, no. 4, pp. 250-271, 2019. <https://doi.org/10.2478/popets-2019-0068>
   Used for: Almost half of 116 owners didn't know recordings were kept permanently.

<a id="ref-51"></a>
51. Daniel J. Dubois, Roman Kolcun, Anna Maria Mandalari, Muhammad Talha Paracha, David Choffnes, Hamed Haddadi. When Speakers Are All Ears: Characterizing Misactivations of IoT Smart Speakers. Proceedings on Privacy Enhancing Technologies, vol. 2020, no. 4, pp. 255-276, 2020. <https://doi.org/10.2478/popets-2020-0072>
   Used for: Smart speakers wake up and record when the wake word wasn't said.

<a id="ref-52"></a>
52. Kai Greshake, Sahar Abdelnabi, Shailesh Mishra, Christoph Endres, Thorsten Holz, Mario Fritz. Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection. arXiv:2302.12173, 2023. <https://arxiv.org/abs/2302.12173>
   Used for: Indirect prompt injection: instructions hidden in content a model reads.

<a id="ref-53"></a>
53. Eugene Bagdasaryan, Tsung-Yin Hsieh, Ben Nassi, Vitaly Shmatikov. Abusing Images and Sounds for Indirect Instruction Injection in Multi-Modal LLMs. arXiv:2307.10490, 2023. <https://arxiv.org/abs/2307.10490>
   Used for: Prompt injection through images and sounds.

<a id="ref-54"></a>
54. Jason A. Donenfeld. WireGuard: Next Generation Kernel Network Tunnel. Proceedings 2017 Network and Distributed System Security Symposium, 2017. <https://doi.org/10.14722/ndss.2017.23160>
   Used for: The encrypted tunnel underneath Tailscale.

<a id="ref-55"></a>
55. European Parliament and Council. Regulation (EU) 2016/679 (General Data Protection Regulation). Official Journal of the European Union, L 119, 2016. <https://eur-lex.europa.eu/eli/reg/2016/679/oj>
   Used for: Article 25, data protection by design and by default.


## Methods and standards

<a id="ref-56"></a>
56. Edwin B. Wilson. Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association, vol. 22, no. 158, pp. 209-212, 1927. <https://doi.org/10.1080/01621459.1927.10502953>
   Used for: The confidence interval used for every percentage here.

<a id="ref-57"></a>
57. Aaron Bangor, Philip T. Kortum, James T. Miller. An Empirical Evaluation of the System Usability Scale. International Journal of Human–Computer Interaction, vol. 24, no. 6, pp. 574-594, 2008. <https://doi.org/10.1080/10447310802205776>
   Used for: How to interpret System Usability Scale scores.

<a id="ref-58"></a>
58. Stephen Robertson, Hugo Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends® in Information Retrieval, vol. 4, no. 1-2, pp. 1-174, 2009. <https://doi.org/10.1561/1500000019>
   Used for: The ranking method in SQLite FTS5, planned for memory search.

<a id="ref-59"></a>
59. I. Fette, A. Melnikov. The WebSocket Protocol. RFC Editor, 2011. <https://doi.org/10.17487/RFC6455>
   Used for: The WebSocket protocol for the phone client.

<a id="ref-60"></a>
60. W3C. Web Content Accessibility Guidelines (WCAG) 2.2. W3C Recommendation, 2023. <https://www.w3.org/TR/WCAG22/>
   Used for: Accessibility criteria for the phone page.

<a id="ref-61"></a>
61. W3C. Secure Contexts. W3C specification. <https://www.w3.org/TR/secure-contexts/>
   Used for: Why browsers only allow camera and mic access over HTTPS.

## Software and model pages

Cite these as software or web pages, with the version and the date you accessed them. Versions are the ones in `uv.lock` on 24 December 2026.

| Project | Version used | Link |
|---|---|---|
| Ollama | 0.40.21 | <https://ollama.com/library/qwen3-vl>, [environment variables](https://docs.ollama.com/faq), [structured outputs](https://docs.ollama.com/capabilities/structured-outputs) |
| llama.cpp | inside Ollama | <https://github.com/ggml-org/llama.cpp> |
| Qwen3-VL | 2B Instruct, Q4_K_M | <https://github.com/QwenLM/Qwen3-VL> |
| Moonshine | useful-moonshine-onnx 20251121 | <https://huggingface.co/UsefulSensors/moonshine> |
| faster-whisper | 1.2.1 | <https://github.com/SYSTRAN/faster-whisper> |
| Silero VAD | v6 | <https://github.com/snakers4/silero-vad> |
| openWakeWord | 0.4.0 | <https://github.com/dscripka/openWakeWord> |
| Piper | piper-tts 1.8.0 | <https://github.com/OHF-Voice/piper1-gpl> |
| Kokoro | kokoro-onnx 0.6.1 | <https://huggingface.co/hexgrad/Kokoro-82M> |
| RF-DETR | 1.12.1 | <https://github.com/roboflow/rf-detr> |
| DINOv2 | ViT-S/14 | <https://github.com/facebookresearch/dinov2> |
| OpenVINO | 2026.5.0 | <https://docs.openvino.ai/2026/index.html>, [NNCF](https://github.com/openvinotoolkit/nncf), [what its telemetry sends](https://docs.openvino.ai/2026/about-openvino/additional-resources/telemetry.html), [telemetry source code](https://github.com/openvinotoolkit/telemetry) |
| ONNX Runtime | 1.32.0 | <https://onnxruntime.ai/>, [privacy statement](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md) |
| RapidOCR | not installed yet | <https://github.com/RapidAI/RapidOCR> |
| SQLite FTS5 | inside sqlcipher3 | <https://sqlite.org/fts5.html> |
| SQLCipher | sqlcipher3 0.7.0 | <https://www.zetetic.net/sqlcipher/> |
| Tailscale Serve | 1.106.6 | <https://tailscale.com/kb/1312/serve> |
| Web Audio API | in the browser | <https://www.w3.org/TR/webaudio/> |
