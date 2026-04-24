# Focal-Directrix Conic Boundaries in ANNs: Single-Branch Geometric Primitives via LLM-Augmented Research

Traditional Artificial Neural Networks (ANNs) primarily rely on hyperplanar decision boundaries $w x + b$. However, real-world classification manifolds are rarely linear, often requiring deep architectures to approximate curved boundaries via piecewise linear segments. This study explores the use of conic sections as a direct, geometrically informed alternative for decision boundaries. By adopting a focal-directrix formulation, we introduce a 'Conic Neuron' capable of representing ellipsoidal, parabolic, and hyperbolic partitions with a guaranteed single-branch topology, addressing the 'ghost branch' issues inherent in traditional quadratic forms.

A defining characteristic of this research is its collaborative AI-human methodology: Large Language Models (Gemini and partly Claude) were utilized as core research partners throughout the study. Their contribution spans the initial literature synthesis and comparative assessment of historical quadratic boundaries to the generation, debugging, and optimization of the functional implementation in JAX. This case study highlights a modern paradigm of 'augmented research,' where AI acts as an active contributor in both theoretical derivation and software execution, significantly accelerating the path from hypothesis to validated code.

## Transparency & AI Disclosure
Conceptual Development & Domain Oversight: The Human Lead identified the necessity for non-linear, single-branch decision boundaries in high-stakes engineering contexts. The AI Collaborator (Gemini) synthesized geometric principles to propose the Focal-Directrix formulation as a solution to the "ghost branch" topological issues found in traditional quadric neurons.

Literature Synthesis: The AI Collaborator performed a comparative analysis of historical studies from the 1990s regarding conic and quadratic neural layers, identifying the novelty of the proposed single-branch constraint and its advantages for robust control.

Mathematical & Software Implementation: The AI Collaborator generated the functional implementation using JAX. This included the derivation of the vectorized conic layer, the application of softplus constraints for eccentricity stability, and the integration of the optax optimization loop.

Testing & Validation: The Human Lead directed the experimental setup using the "Two Moons" benchmark. The AI Collaborator optimized the learning rates and neuron counts (scaling from 4 to 8 neurons) to achieve full classification coverage while maintaining geometric interpretability.

Documentation & Technical Writing: The draft abstract, research project title, and GitHub documentation were iteratively refined through a collaborative dialogue between the Human and AI.
