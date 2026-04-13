from python_metric_learning.distances import CosineSimilarity
from python_metric_learning.reducers import AvgNonZeroReducer
from python_metric_learning.utils import common_functions as c_f
from python_metric_learning.utils import loss_and_miner_utils as lmu
from python_metric_learning.generic_pair_loss import GenericPairLoss

# Adapted from https://github.com/HobbitLong/SupContrast with additional weighting.
class SupConLoss(GenericPairLoss):
    def __init__(self, temperature=0.1, same_person_weight=0.5, diff_person_weight=1.0, **kwargs):
        """
        Initializes the SupConLoss.

        Parameters:
          temperature (float): Temperature scaling for the logits.
          same_person_weight (float): Weight to assign to positive pairs from the same person.
          diff_person_weight (float): Weight to assign to positive pairs from different persons.
          **kwargs: Other keyword arguments passed to the GenericPairLoss.
        """
        super().__init__(mat_based_loss=True, **kwargs)
        self.temperature = temperature
        self.same_person_weight = same_person_weight
        self.diff_person_weight = diff_person_weight
        self.add_to_recordable_attributes(list_of_names=["temperature"], is_stat=False)

    def _compute_weight_matrix(self, person_ids, pos_mask):
        """
        Given a tensor of person IDs (shape: (N,)) and a binary positive mask (shape: (N, N)),
        compute a weight matrix W (shape: (N, N)) such that for a positive pair (i, j):
          W[i, j] = same_person_weight   if person_ids[i] == person_ids[j]
                  = diff_person_weight    otherwise.
        Non-positive pairs (where pos_mask==0) will remain zero.

        Parameters:
          person_ids (Tensor): shape (N,) with person IDs.
          pos_mask (Tensor): shape (N, N) binary mask indicating positive pairs.

        Returns:
          weight_matrix (Tensor): shape (N, N) with weights for positive pairs.
        """
        device = person_ids.device
        # Reshape person_ids to (N, 1) to compare all pairs.
        person_ids = person_ids.unsqueeze(1)  # (N, 1)
        weight_matrix = torch.where(
            torch.eq(person_ids, person_ids.t()),
            torch.tensor(self.same_person_weight, device=device),
            torch.tensor(self.diff_person_weight, device=device)
        )
        # Only keep weights for the positive pairs.
        weight_matrix = weight_matrix * pos_mask
        return weight_matrix

    def _compute_loss(self, mat, pos_mask, neg_mask, weight_matrix=None):
        """
        Computes the supervised contrastive loss.

        If a weight_matrix is provided, the log probabilities for positive pairs are reweighted.

        Parameters:
          mat (Tensor): The similarity matrix between embeddings.
          pos_mask (Tensor): Binary mask (shape: (N, N)) for positive pairs.
          neg_mask (Tensor): Binary mask (shape: (N, N)) for negative pairs.
          weight_matrix (Tensor, optional): Weight matrix (shape: (N, N)) for positive pairs.
                                            If None, no reweighting is applied.

        Returns:
          A dict containing the per-sample losses.
        """
        if pos_mask.bool().any() and neg_mask.bool().any():
            # If the distance is not inverted, then flip sign.
            if not self.distance.is_inverted:
                mat = -mat
            # Scale by temperature.
            mat = mat / self.temperature

            # Numerical stability: subtract rowwise maximum.
            mat_max, _ = mat.max(dim=1, keepdim=True)
            mat = mat - mat_max.detach()

            # Compute denominator over both positive and negative pairs.
            denominator = lmu.logsumexp(
                mat, keep_mask=(pos_mask + neg_mask).bool(), add_one=False, dim=1
            )
            log_prob = mat - denominator

            if weight_matrix is not None:
                # Use the provided weight_matrix to weight positive log-probabilities.
                mean_log_prob_pos = (weight_matrix * log_prob).sum(dim=1) / (
                    weight_matrix.sum(dim=1) + c_f.small_val(mat.dtype)
                )
            else:
                # Standard formulation: all positive pairs are weighted equally.
                mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / (
                    pos_mask.sum(dim=1) + c_f.small_val(mat.dtype)
                )

            return {
                "loss": {
                    "losses": -mean_log_prob_pos,
                    "indices": c_f.torch_arange_from_size(mat),
                    "reduction_type": "element",
                }
            }
        return self.zero_losses()

    def forward(self, embeddings, labels, person_ids=None):
        """
        Forward pass for the loss.

        Parameters:
          embeddings (Tensor): Embeddings for the batch.
          labels (Tensor): Activity labels (used to construct the positive mask).
          person_ids (Tensor, optional): Person IDs for each sample.
                                         If provided, the loss will weight positive pairs
                                         based on whether the pair comes from the same person
                                         or from different persons.

        Returns:
          A dictionary with the computed loss.
        """
        # Compute the pairwise distance (or similarity) matrix.
        mat = self.distance(embeddings, embeddings)
        # Construct positive mask based on labels.
        # (GenericPairLoss or its parent class is assumed to provide a method for this.)
        pos_mask = self.get_labels_mask(labels)
        # Negatives are defined as the complement.
        neg_mask = 1 - pos_mask

        if person_ids is not None:
            # Compute a weight matrix from person_ids.
            weight_matrix = self._compute_weight_matrix(person_ids, pos_mask)
        else:
            weight_matrix = None

        return self._compute_loss(mat, pos_mask, neg_mask, weight_matrix)

    def get_default_reducer(self):
        return AvgNonZeroReducer()

    def get_default_distance(self):
        return CosineSimilarity()
