# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Processor class for Qwen2.5Omni.
"""

import re
from dataclasses import dataclass, field

import numpy as np

from ...feature_extraction_utils import BatchFeature
from ...image_utils import ImageInput
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack, VideosKwargs
from ...tokenization_utils_base import AudioInput, PreTokenizedInput, TextInput
from ...utils import auto_docstring
from ...video_utils import VideoInput


# Redefine kwargs for videos because Qwen-Omni uses some kwargs for processing omni
# and does not use them in video processor class
class Qwen2_5_OmniVideosKwargs(VideosKwargs, total=False):
    """
    min_pixels (`int`, *optional*):
        Minimum number of pixels (height × width) for video frames after resizing. Frames smaller than this
        threshold will be upscaled to meet the minimum requirement.
    max_pixels (`int`, *optional*):
        Maximum number of pixels (height × width) for video frames after resizing. Frames larger than this
        threshold will be downscaled to fit within the limit.
    patch_size (`int`, *optional*):
        The spatial patch size used by the vision encoder. Video frames are divided into patches of this size
        in both height and width dimensions.
    temporal_patch_size (`int`, *optional*):
        The temporal patch size used by the vision encoder. This determines how many consecutive frames are
        grouped together as a single temporal patch.
    merge_size (`int`, *optional*):
        The merge size used for combining spatial patches. Multiple patches are merged together to reduce the
        sequence length while maintaining spatial information.
    min_frames (`int`, *optional*):
        Minimum number of frames to extract from the video. Videos with fewer frames will be padded or repeated
        to meet this requirement.
    max_frames (`int`, *optional*):
        Maximum number of frames to extract from the video. Longer videos will be truncated or sampled to fit
        within this limit.
    use_audio_in_video (`bool`, *optional*, defaults to `False`):
        Whether to incorporate audio information when processing videos. When enabled, audio tokens are
        interleaved with video tokens based on temporal alignment, creating a unified multimodal representation.
    seconds_per_chunk (`float`, *optional*, defaults to `2.0`):
        The duration (in seconds) of each video chunk when splitting long videos. This parameter controls how
        videos are divided into temporal segments for processing.
    position_id_per_seconds (`int` or `float`, *optional*, defaults to `25`):
        The number of position IDs allocated per second of video. This parameter controls the temporal resolution
        of position embeddings and is used to align video tokens with audio tokens when `use_audio_in_video=True`.
    """

    min_pixels: int
    max_pixels: int
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    min_frames: int
    max_frames: int
    use_audio_in_video: bool
    seconds_per_chunk: float
    position_id_per_seconds: int | float


@dataclass
class Qwen2_5OmniProcessorStreamState:
    """
    Buffering state of time-chunked (streaming) processing, carried across `process_stream_chunk` calls.

    Media samples are buffered until a full time chunk (default 2 seconds) is available for every fed modality, then
    the chunk's placeholder tokens are emitted in the same interleaved order as the offline `__call__` layout, so
    that the concatenated streaming outputs match the offline outputs token by token.

    Attributes:
            use_audio_in_video (`bool`, *optional*, defaults to `True`): <fill_docstring>
            fps (`float`, *optional*, defaults to 2.0): <fill_docstring>
            second_per_grid (`float`, *optional*, defaults to 1.0): <fill_docstring>
            tokens_per_chunk (`int`, *optional*, defaults to 50): <fill_docstring>
            position_id_per_seconds (`float`, *optional*, defaults to 25.0): <fill_docstring>
            videos_kwargs (`dict`, *optional*, defaults to `<factory>`): <fill_docstring>
            audio_buffer (`numpy.ndarray | None`, *optional*): <fill_docstring>
            mel_frames_emitted (`int`, *optional*, defaults to 0): <fill_docstring>
            audio_tokens_emitted (`int`, *optional*, defaults to 0): <fill_docstring>
            frame_buffer (`list`, *optional*, defaults to `<factory>`): <fill_docstring>
            grids_emitted (`int`, *optional*, defaults to 0): <fill_docstring>
            video_chunk_index (`int`, *optional*, defaults to 0): <fill_docstring>
            video_hw (`tuple | None`, *optional*): <fill_docstring>
            block_kind (`str | None`, *optional*): <fill_docstring>
            bos_emitted (`bool`, *optional*, defaults to `False`): <fill_docstring>
            eos_emitted (`bool`, *optional*, defaults to `False`): <fill_docstring>
            windows_emitted (`int`, *optional*, defaults to 0): <fill_docstring>
    """

    use_audio_in_video: bool = True
    fps: float = 2.0
    second_per_grid: float = 1.0
    tokens_per_chunk: int = 50
    position_id_per_seconds: float = 25.0
    videos_kwargs: dict = field(default_factory=dict)
    audio_buffer: np.ndarray | None = None
    mel_frames_emitted: int = 0
    audio_tokens_emitted: int = 0
    frame_buffer: list = field(default_factory=list)
    grids_emitted: int = 0
    video_chunk_index: int = 0
    video_hw: tuple | None = None
    block_kind: str | None = None
    bos_emitted: bool = False
    eos_emitted: bool = False
    windows_emitted: int = 0


class Qwen2_5OmniProcessorKwargs(ProcessingKwargs, total=False):
    videos_kwargs: Qwen2_5_OmniVideosKwargs

    _defaults = {
        "text_kwargs": {
            "padding": False,
            "padding_side": "left",
        },
        "videos_kwargs": {
            "seconds_per_chunk": 2.0,
            "position_id_per_seconds": 25,
            "use_audio_in_video": False,
            "size": {
                "shortest_edge": 128 * 28 * 28,
                "longest_edge": 768 * 28 * 28,
            },
        },
        "audio_kwargs": {
            "sampling_rate": 16000,
            "padding": "max_length",
            "return_attention_mask": True,
        },
    }


@auto_docstring
class Qwen2_5OmniProcessor(ProcessorMixin):
    def __init__(
        self, image_processor=None, video_processor=None, feature_extractor=None, tokenizer=None, chat_template=None
    ):
        super().__init__(image_processor, video_processor, feature_extractor, tokenizer, chat_template=chat_template)
        self.image_token = self.tokenizer.image_token
        self.audio_token = self.tokenizer.audio_token
        self.video_token = self.tokenizer.video_token
        self.vision_bos_token = self.tokenizer.vision_bos_token
        self.vision_eos_token = self.tokenizer.vision_eos_token
        self.audio_bos_token = self.tokenizer.audio_bos_token
        self.audio_eos_token = self.tokenizer.audio_eos_token

    @auto_docstring
    def __call__(
        self,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] = None,
        images: ImageInput | None = None,
        videos: VideoInput | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[Qwen2_5OmniProcessorKwargs],
    ) -> BatchFeature:
        if text is None:
            raise ValueError("You need to specify either a `text` input to process.")

        output_kwargs = self._merge_kwargs(
            Qwen2_5OmniProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        seconds_per_chunk = output_kwargs["videos_kwargs"].pop("seconds_per_chunk")
        position_id_per_seconds = output_kwargs["videos_kwargs"].pop("position_id_per_seconds")
        use_audio_in_video = output_kwargs["videos_kwargs"].pop("use_audio_in_video")

        if audio is not None:
            output_kwargs["audio_kwargs"]["padding"] = "max_length"  # Support "max_length" padding only here
            audio_inputs = self.feature_extractor(audio, **output_kwargs["audio_kwargs"])
            audio_inputs["feature_attention_mask"] = audio_inputs.pop(
                "attention_mask"
            )  # rename feature_attention_mask to prevent conflicts later on
            audio_inputs["input_features"] = audio_inputs.pop(
                "input_features"
            )  # rename input_features to prevent conflicts later on
            input_lengths = (audio_inputs["feature_attention_mask"].sum(-1) - 1) // 2 + 1
            audio_lengths = iter((input_lengths - 2) // 2 + 1)
        else:
            audio_inputs = {}
            audio_lengths = iter([])

        if images is not None:
            images_inputs = self.image_processor(images=images, **output_kwargs["images_kwargs"])
            image_grid_thw = iter(images_inputs["image_grid_thw"])
        else:
            images_inputs = {}
            image_grid_thw = iter([])

        if videos is not None:
            videos_inputs = self.video_processor(videos=videos, **output_kwargs["videos_kwargs"])

            fps = output_kwargs["videos_kwargs"].get("fps", 2.0)
            video_grid_thw = videos_inputs["video_grid_thw"]
            second_per_grid_ts = [self.video_processor.temporal_patch_size / fps] * len(video_grid_thw)
            videos_inputs["video_second_per_grid"] = second_per_grid_ts

            video_grid_thw = iter(video_grid_thw)
            video_second_per_grid = iter(second_per_grid_ts)
        else:
            videos_inputs = {}
            video_grid_thw = iter([])
            video_second_per_grid = iter([])

        if not isinstance(text, list):
            text = [text]

        if images is not None or videos is not None or audio is not None:
            text = self.replace_multimodal_special_tokens(
                text,
                audio_lengths,
                image_grid_thw,
                video_grid_thw,
                video_second_per_grid=video_second_per_grid,
                use_audio_in_video=use_audio_in_video,
                position_id_per_seconds=position_id_per_seconds,
                seconds_per_chunk=seconds_per_chunk,
            )

        texts_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        return BatchFeature(
            data={**texts_inputs, **images_inputs, **videos_inputs, **audio_inputs},
            tensor_type=kwargs.get("return_tensors"),
        )

    def replace_multimodal_special_tokens(
        self,
        text,
        audio_lengths,
        image_grid_thw,
        video_grid_thw,
        video_second_per_grid,
        use_audio_in_video,
        position_id_per_seconds,
        seconds_per_chunk,
    ):
        # Extend mm token length
        merge_length_image = self.image_processor.merge_size**2
        merge_length_video = self.video_processor.merge_size**2

        processed_text = []
        for sample in text:
            positions = []
            special_tokens = [re.escape(tok) for tok in [self.audio_token, self.image_token, self.video_token]]
            pattern = "|".join(special_tokens)
            positions = sorted([(match.start(), match.group()) for match in re.finditer(pattern, sample)])
            positions.sort(key=lambda x: x[0])

            for _, special_token in positions:
                if special_token == self.audio_token:
                    sample = sample.replace(self.audio_token, "<|audio_placeholder|>" * next(audio_lengths), 1)
                elif special_token == self.image_token:
                    image_seq_length = next(image_grid_thw).prod() // merge_length_image
                    sample = sample.replace(self.image_token, "<|image_placeholder|>" * image_seq_length, 1)
                elif special_token == self.video_token:
                    if not use_audio_in_video:
                        video_seq_length = next(video_grid_thw).prod() // merge_length_video
                        sample = sample.replace(self.video_token, "<|video_placeholder|>" * video_seq_length, 1)
                    else:
                        audio_token_indices = np.arange(next(audio_lengths))
                        curr_video_grid_thw = next(video_grid_thw)
                        height = curr_video_grid_thw[1] // self.video_processor.merge_size
                        width = curr_video_grid_thw[2] // self.video_processor.merge_size
                        video_token_indices = np.arange(curr_video_grid_thw[0]).reshape(-1, 1, 1)
                        video_token_indices = np.broadcast_to(
                            video_token_indices, (video_token_indices.shape[0], height, width)
                        ).reshape(-1)
                        video_token_indices = (
                            video_token_indices * next(video_second_per_grid) * position_id_per_seconds
                        )

                        tokens_per_chunk = int(position_id_per_seconds * seconds_per_chunk)
                        video_chunk_indexes = self.get_chunked_index(video_token_indices, tokens_per_chunk)
                        audio_chunk_indexes = self.get_chunked_index(audio_token_indices, tokens_per_chunk)

                        placeholder_string = self.vision_bos_token + self.audio_bos_token
                        for j in range(max(len(video_chunk_indexes), len(audio_chunk_indexes))):
                            if j < len(video_chunk_indexes):
                                video_seq_length = video_chunk_indexes[j][1] - video_chunk_indexes[j][0]
                                placeholder_string += "<|video_placeholder|>" * video_seq_length
                            if j < len(audio_chunk_indexes):
                                audio_seq_length = audio_chunk_indexes[j][1] - audio_chunk_indexes[j][0]
                                placeholder_string += "<|audio_placeholder|>" * audio_seq_length
                        placeholder_string += self.audio_eos_token + self.vision_eos_token
                        sample = sample.replace(
                            self.vision_bos_token + self.video_token + self.vision_eos_token,
                            placeholder_string,
                            1,
                        )

            sample = sample.replace("<|audio_placeholder|>", self.audio_token)
            sample = sample.replace("<|image_placeholder|>", self.image_token)
            sample = sample.replace("<|video_placeholder|>", self.video_token)
            processed_text.append(sample)
        return processed_text

    def get_chunked_index(self, token_indices: np.ndarray, tokens_per_chunk: int) -> list[tuple[int, int]]:
        """
        Splits token index list into chunks based on token value ranges.

        Given a list of token indices, returns a list of (start, end) index tuples representing
        slices of the list where the token values fall within successive ranges of `t_ntoken_per_chunk`.

        For example, if `t_ntoken_per_chunk` is 1000, the function will create chunks such that:
        - the first chunk contains token values < 1000,
        - the second chunk contains values >= 1000 and < 2000, and so on.

        Parameters:
            token_indices (`np.ndarray`): A monotonically increasing list of token index values.
            t_ntoken_per_chunk (`int`): Number of tokens per chunk (used as the chunk size threshold).

        Returns:
            `list[tuple[int, int]]`: A list of tuples, each representing the start (inclusive)
                                and end (exclusive) indices of a chunk in `token_indices`.
        """

        def _iter():
            i, start_idx = 0, 0  # skip bos token
            current_chunk = 1
            while i < len(token_indices):  # skip eos token
                if token_indices[i] >= current_chunk * tokens_per_chunk:
                    yield (start_idx, i)
                    start_idx = i
                    current_chunk += 1
                i += 1
            yield (start_idx, len(token_indices))

        return list(_iter())

    def init_stream(
        self,
        use_audio_in_video: bool = True,
        fps: float = 2.0,
        seconds_per_chunk: float | None = None,
        position_id_per_seconds: float | None = None,
        **videos_kwargs,
    ):
        """
        Creates the buffering state of one time-chunked media stream (one media block).

        Media fed to `process_stream_chunk` with this state is emitted as one block: `<vision_bos><audio_bos>` ...
        `<audio_eos><vision_eos>` when `use_audio_in_video=True` (audio and video interleaved per time chunk), or a
        single-modality `<audio_bos>`...`<audio_eos>` / `<vision_bos>`...`<vision_eos>` block otherwise. Open a new
        stream for each media block.

        Args:
            use_audio_in_video (`bool`, *optional*, defaults to `True`):
                Whether audio and video tokens are interleaved per time chunk in one block.
            fps (`float`, *optional*, defaults to 2.0):
                Frames per second of the fed video frames.
            seconds_per_chunk (`float`, *optional*):
                Duration of one time chunk. Defaults to the processor default (2 seconds).
            position_id_per_seconds (`float`, *optional*):
                Number of temporal position ids per second. Defaults to the processor default (25).
            videos_kwargs:
                Additional keyword arguments forwarded to the video processor for each chunk.
        """
        defaults = dict(Qwen2_5OmniProcessorKwargs._defaults["videos_kwargs"])
        if seconds_per_chunk is None:
            seconds_per_chunk = defaults["seconds_per_chunk"]
        if position_id_per_seconds is None:
            position_id_per_seconds = defaults["position_id_per_seconds"]
        merged_videos_kwargs = {
            key: value
            for key, value in defaults.items()
            if key not in ("seconds_per_chunk", "position_id_per_seconds", "use_audio_in_video")
        }
        merged_videos_kwargs.update(videos_kwargs)
        merged_videos_kwargs["do_sample_frames"] = False
        return Qwen2_5OmniProcessorStreamState(
            use_audio_in_video=use_audio_in_video,
            fps=fps,
            second_per_grid=self.video_processor.temporal_patch_size / fps,
            tokens_per_chunk=int(position_id_per_seconds * seconds_per_chunk),
            position_id_per_seconds=float(position_id_per_seconds),
            videos_kwargs=merged_videos_kwargs,
        )

    def process_stream_chunk(
        self,
        state,
        audio=None,
        videos=None,
        final: bool = False,
        max_windows: int | None = None,
        return_tensors=None,
    ) -> BatchFeature:
        """
        Buffers incoming media samples and emits the token ids and features of every completed time chunk.

        Incoming audio samples and video frames are buffered in `state`; whenever a full time chunk (default 2
        seconds) is available for every fed modality, its placeholder tokens are emitted in the same interleaved
        order as the offline `__call__` layout, so that concatenating the `input_ids` of successive calls yields
        exactly the offline token sequence. Calls may return empty `input_ids` while buffering. `final=True`
        flushes the remaining buffered media as trailing chunks; call `close_stream` afterwards (in the duplex
        protocol: after the last chunk's assistant text) to emit the block's eos token(s).

        The emitted `input_features` are computed over the buffered waveform only; the log-mel normalization uses
        the running maximum of the audio seen so far instead of the global maximum of the complete audio, which is
        the one approximation of streaming mode relative to offline processing.

        Args:
            state (`Qwen2_5OmniProcessorStreamState`):
                State created by `init_stream`, updated in place.
            audio (`np.ndarray`, *optional*):
                Waveform samples (16 kHz mono) arriving since the previous call.
            videos (`np.ndarray` or `list`, *optional*):
                Video frames arriving since the previous call, at `state.fps` frames per second.
            final (`bool`, *optional*, defaults to `False`):
                Whether the stream ends here; flushes buffers and emits the block eos token(s).
            max_windows (`int`, *optional*):
                Maximum number of time chunks to emit in this call. Remaining complete chunks stay buffered and
                are emitted by subsequent calls; used to insert per-chunk text slots between backlogged chunks.
            return_tensors (`str`, *optional*):
                Tensor type of the returned `BatchFeature`.

        Returns:
            `BatchFeature` with `input_ids`/`attention_mask` of this increment and, when media is emitted,
            `input_features`/`feature_attention_mask` and/or `pixel_values_videos`/`video_grid_thw`/
            `video_second_per_grid` covering exactly the emitted placeholder tokens.
        """
        if state.eos_emitted:
            raise ValueError("This stream is already closed (`final=True` was already processed).")
        if audio is not None:
            audio = np.asarray(audio, dtype=np.float32)
            state.audio_buffer = audio if state.audio_buffer is None else np.concatenate([state.audio_buffer, audio])
        if videos is not None:
            state.frame_buffer.extend(list(videos))

        parts, features = self._stream_emit(state, final=final, max_windows=max_windows)
        text = "".join(part_text for _, part_text in parts)
        input_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"] if text else []
        data = {"input_ids": [input_ids], "attention_mask": [[1] * len(input_ids)]}
        data.update(features)
        return BatchFeature(data=data, tensor_type=return_tensors)

    def build_duplex_sequence(
        self,
        audio=None,
        videos=None,
        text_segments: dict | None = None,
        prefix_text: str = "",
        suffix_text: str = "",
        chunk_end_token: str = "<|fim_pad|>",
        use_audio_in_video: bool = True,
        fps: float = 2.0,
        return_tensors=None,
        **stream_kwargs,
    ) -> BatchFeature:
        """
        Builds a complete duplex training sequence: media time chunks interleaved with per-chunk assistant text.

        The media layout is identical to feeding the same media through `process_stream_chunk`; after each time
        chunk, the assistant text of that chunk (empty string when silent) followed by `chunk_end_token` is
        inserted. `labels` supervise only the assistant text and `chunk_end_token` positions.

        Args:
            audio (`np.ndarray`, *optional*):
                The complete waveform (16 kHz mono).
            videos (`np.ndarray` or `list`, *optional*):
                The complete video frames at `fps` frames per second.
            text_segments (`dict`, *optional*):
                Mapping of time chunk index to the assistant text of that chunk. Chunks without an entry are
                silent (bare `chunk_end_token`).
            prefix_text (`str`, *optional*):
                Text preceding the media block (e.g. an applied chat template prefix).
            suffix_text (`str`, *optional*):
                Text following the media block.
            chunk_end_token (`str`, *optional*, defaults to `"<|fim_pad|>"`):
                Token closing each time chunk's assistant text slot.
            use_audio_in_video (`bool`, *optional*, defaults to `True`):
                Whether audio and video tokens are interleaved per time chunk in one block.
            fps (`float`, *optional*, defaults to 2.0):
                Frames per second of the video frames.
            return_tensors (`str`, *optional*):
                Tensor type of the returned `BatchFeature`.
            stream_kwargs:
                Additional keyword arguments forwarded to `init_stream`.

        Returns:
            `BatchFeature` with `input_ids`, `attention_mask`, `labels` and the media features of the sequence.
        """
        state = self.init_stream(use_audio_in_video=use_audio_in_video, fps=fps, **stream_kwargs)
        if audio is not None:
            state.audio_buffer = np.asarray(audio, dtype=np.float32)
        if videos is not None:
            state.frame_buffer = list(videos)
        parts, features = self._stream_emit(state, final=True)

        remaining_segments = dict(text_segments or {})
        input_ids, labels = [], []

        def _append(piece_text, is_target):
            piece = self.tokenizer(piece_text, add_special_tokens=False)["input_ids"]
            input_ids.extend(piece)
            labels.extend(piece if is_target else [-100] * len(piece))

        if prefix_text:
            _append(prefix_text, False)
        window_index = 0
        for part_kind, part_text in parts:
            _append(part_text, False)
            if part_kind == "window":
                _append(remaining_segments.pop(window_index, "") + chunk_end_token, True)
                window_index += 1
        if remaining_segments:
            raise ValueError(
                f"`text_segments` contains chunk indices {sorted(remaining_segments)} but the media only spans "
                f"{window_index} time chunks."
            )
        eos_part = self._close_part(state)
        if eos_part is not None:
            _append(eos_part[1], False)
        if suffix_text:
            _append(suffix_text, False)

        data = {"input_ids": [input_ids], "attention_mask": [[1] * len(input_ids)], "labels": [labels]}
        data.update(features)
        return BatchFeature(data=data, tensor_type=return_tensors)

    @staticmethod
    def _audio_token_count(num_mel_frames: int) -> int:
        """Number of audio placeholder tokens produced by the audio encoder for `num_mel_frames` mel frames."""
        return (((num_mel_frames - 1) // 2 + 1) - 2) // 2 + 1

    def _stream_mel(self, state, final: bool):
        """
        Log-mel spectrogram of the buffered waveform and the number of emittable frames.

        Before `final`, a frame is emittable only once its full STFT window is covered by real samples, so its
        value can no longer change when more audio arrives. At `final`, the frame count matches the offline
        `feature_attention_mask` (one frame per started hop), with the tail computed over zero padding exactly
        like the offline path.
        """
        n_fft, hop = self.feature_extractor.n_fft, self.feature_extractor.hop_length
        num_samples = 0 if state.audio_buffer is None else len(state.audio_buffer)
        if num_samples == 0:
            return None, 0
        if final:
            num_frames = -(-num_samples // hop)
            waveform = np.concatenate(
                [state.audio_buffer, np.zeros(num_frames * hop + n_fft - num_samples, dtype=np.float32)]
            )
        else:
            half_window = n_fft // 2
            num_frames = (num_samples - half_window) // hop + 1 if num_samples >= half_window else 0
            if num_frames <= state.mel_frames_emitted:
                return None, num_frames
            waveform = state.audio_buffer
        mel = self.feature_extractor(
            waveform,
            sampling_rate=self.feature_extractor.sampling_rate,
            padding="do_not_pad",
            truncation=False,
            return_attention_mask=False,
            return_tensors="np",
        )["input_features"][0]
        return mel, num_frames

    def _next_video_chunk_end(self, state) -> int:
        """First grid index after the currently filling video chunk (mirrors the `get_chunked_index` crossings)."""
        threshold = (state.video_chunk_index + 1) * state.tokens_per_chunk
        grid = state.grids_emitted + 1
        while grid * state.second_per_grid * state.position_id_per_seconds < threshold:
            grid += 1
        return grid

    def _stream_emit(self, state, final: bool = False, max_windows: int | None = None):
        """
        Advances the stream state, emitting every currently complete time chunk (at most `max_windows` of them).

        Returns `(parts, features)`: `parts` is a list of `(kind, text)` tuples with kind `"bos"`, `"window"` or
        `"eos"` in emission order, and `features` holds the media tensors covering exactly the emitted placeholder
        tokens.
        """
        temporal_patch_size = self.video_processor.temporal_patch_size
        merge_size = self.video_processor.merge_size
        # mel frames per audio token: conv stride 2 followed by the audio encoder's average pooling of 2
        mel_per_audio_token = 4
        mel_per_window = mel_per_audio_token * state.tokens_per_chunk

        audio_fed = state.mel_frames_emitted > 0 or (state.audio_buffer is not None and len(state.audio_buffer) > 0)
        video_fed = state.grids_emitted > 0 or len(state.frame_buffer) > 0
        if not state.use_audio_in_video and audio_fed and video_fed:
            raise ValueError(
                "Feeding both audio and video with `use_audio_in_video=False` is not supported in streaming mode; "
                "open one stream per modality instead."
            )

        mel, num_mel_frames = self._stream_mel(state, final=final)
        if final:
            grids_available = state.grids_emitted + -(-len(state.frame_buffer) // temporal_patch_size)
        else:
            grids_available = state.grids_emitted + len(state.frame_buffer) // temporal_patch_size

        mel_start, grid_start = state.mel_frames_emitted, state.grids_emitted
        windows = []  # (num_video_grids, num_audio_tokens) per emitted time chunk

        def window_budget_left():
            return max_windows is None or len(windows) < max_windows

        if state.use_audio_in_video and (audio_fed or video_fed):
            while window_budget_left():
                end_grid = self._next_video_chunk_end(state)
                video_ready = grids_available >= end_grid
                audio_ready = num_mel_frames >= state.mel_frames_emitted + mel_per_window
                if video_ready and audio_ready:
                    windows.append((end_grid - state.grids_emitted, state.tokens_per_chunk))
                    state.grids_emitted = end_grid
                    state.video_chunk_index += 1
                    state.mel_frames_emitted += mel_per_window
                    state.audio_tokens_emitted += state.tokens_per_chunk
                    state.windows_emitted += 1
                    continue
                if not final:
                    break
                # flush the remaining media as trailing chunks, paired ordinally like the offline layout
                total_audio_tokens = self._audio_token_count(num_mel_frames) if num_mel_frames > 0 else 0
                video_left = state.grids_emitted < grids_available
                audio_left = state.audio_tokens_emitted < total_audio_tokens
                if not video_left and not audio_left:
                    break
                num_grids = 0
                if video_left:
                    end_grid = min(self._next_video_chunk_end(state), grids_available)
                    num_grids = end_grid - state.grids_emitted
                    state.grids_emitted = end_grid
                    state.video_chunk_index += 1
                num_audio_tokens = 0
                if audio_left:
                    num_audio_tokens = min(state.tokens_per_chunk, total_audio_tokens - state.audio_tokens_emitted)
                    state.audio_tokens_emitted += num_audio_tokens
                    if state.audio_tokens_emitted == total_audio_tokens:
                        state.mel_frames_emitted = num_mel_frames
                    else:
                        state.mel_frames_emitted += mel_per_window
                windows.append((num_grids, num_audio_tokens))
                state.windows_emitted += 1
        elif audio_fed:
            while window_budget_left() and num_mel_frames >= state.mel_frames_emitted + mel_per_window:
                windows.append((0, state.tokens_per_chunk))
                state.mel_frames_emitted += mel_per_window
                state.audio_tokens_emitted += state.tokens_per_chunk
                state.windows_emitted += 1
            if final and window_budget_left():
                total_audio_tokens = self._audio_token_count(num_mel_frames) if num_mel_frames > 0 else 0
                if total_audio_tokens > state.audio_tokens_emitted:
                    windows.append((0, total_audio_tokens - state.audio_tokens_emitted))
                    state.audio_tokens_emitted = total_audio_tokens
                    state.mel_frames_emitted = num_mel_frames
                    state.windows_emitted += 1
        elif video_fed:
            if window_budget_left() and grids_available > state.grids_emitted:
                windows.append((grids_available - state.grids_emitted, 0))
                state.grids_emitted = grids_available
                state.windows_emitted += 1

        # media features covering the emitted placeholder tokens
        features = {}
        num_new_grids = state.grids_emitted - grid_start
        video_tokens_per_grid = 0
        if num_new_grids > 0:
            num_frames_needed = num_new_grids * temporal_patch_size
            frames = state.frame_buffer[:num_frames_needed]
            del state.frame_buffer[: len(frames)]
            video_inputs = self.video_processor(videos=[np.stack(frames)], **state.videos_kwargs)
            grid = video_inputs["video_grid_thw"][0]
            if int(grid[0]) != num_new_grids:
                raise ValueError(
                    f"The video processor produced {int(grid[0])} temporal grids for {len(frames)} frames, "
                    f"expected {num_new_grids}."
                )
            if state.video_hw is None:
                state.video_hw = (int(grid[1]), int(grid[2]))
            elif state.video_hw != (int(grid[1]), int(grid[2])):
                raise ValueError(
                    f"Video frame grid changed from {state.video_hw} to {(int(grid[1]), int(grid[2]))} mid-stream; "
                    "all frames of one stream must share the same size."
                )
            features["pixel_values_videos"] = video_inputs["pixel_values_videos"]
            features["video_grid_thw"] = video_inputs["video_grid_thw"]
            features["video_second_per_grid"] = [state.second_per_grid]
        if state.video_hw is not None:
            video_tokens_per_grid = state.video_hw[0] * state.video_hw[1] // merge_size**2
        num_new_mel = state.mel_frames_emitted - mel_start
        if num_new_mel > 0:
            features["input_features"] = np.asarray([mel[:, mel_start : state.mel_frames_emitted]], dtype=np.float32)
            features["feature_attention_mask"] = np.ones((1, num_new_mel), dtype=np.int64)

        # placeholder token layout of the emitted chunks
        parts = []
        if windows and not state.bos_emitted:
            if state.use_audio_in_video:
                state.block_kind = "av"
                parts.append(("bos", self.vision_bos_token + self.audio_bos_token))
            elif audio_fed:
                state.block_kind = "audio"
                parts.append(("bos", self.audio_bos_token))
            else:
                state.block_kind = "video"
                parts.append(("bos", self.vision_bos_token))
            state.bos_emitted = True
        for num_grids, num_audio_tokens in windows:
            if num_grids > 0 and video_tokens_per_grid == 0:
                raise ValueError("Video grid size is unknown; the video processor returned no grid for this chunk.")
            parts.append(
                (
                    "window",
                    self.video_token * (num_grids * video_tokens_per_grid) + self.audio_token * num_audio_tokens,
                )
            )
        return parts, features

    def _close_part(self, state):
        """Marks the stream closed and returns its eos part (`None` when no block was ever opened)."""
        state.eos_emitted = True
        if not state.bos_emitted:
            return None
        if state.block_kind == "av":
            return ("eos", self.audio_eos_token + self.vision_eos_token)
        if state.block_kind == "audio":
            return ("eos", self.audio_eos_token)
        return ("eos", self.vision_eos_token)

    def close_stream(self, state, return_tensors=None) -> BatchFeature:
        """
        Closes the media block, emitting its eos token(s).

        Call after the last `process_stream_chunk(..., final=True)` — and, in the duplex protocol, after the last
        time chunk's assistant text — so the eos pair ends the block like the offline layout.
        """
        if state.eos_emitted:
            raise ValueError("This stream is already closed.")
        part = self._close_part(state)
        input_ids = self.tokenizer(part[1], add_special_tokens=False)["input_ids"] if part is not None else []
        return BatchFeature(
            data={"input_ids": [input_ids], "attention_mask": [[1] * len(input_ids)]}, tensor_type=return_tensors
        )

    def post_process_image_text_to_text(self, generated_outputs, skip_special_tokens=True, **kwargs):
        """
        Post-process the output of a vlm to decode the text.

        Args:
            generated_outputs (`torch.Tensor` or `np.ndarray`):
                The output of the model `generate` function. The output is expected to be a tensor of shape `(batch_size, sequence_length)`
                or `(sequence_length,)`.
            skip_special_tokens (`bool`, *optional*, defaults to `True`):
                Whether or not to remove special tokens in the output. Argument passed to the tokenizer's `batch_decode` method.
            **kwargs:
                Additional arguments to be passed to the tokenizer's `batch_decode method`.

        Returns:
            `list[str]`: The decoded text.
        """
        return self.tokenizer.batch_decode(generated_outputs[0], skip_special_tokens=skip_special_tokens, **kwargs)

    def post_process_multimodal_output(
        self, generated_outputs, skip_special_tokens=True, generation_mode=None, **kwargs
    ):
        """
        Post-process the output of a multimodal model to return the requested modality output.
        If the model cannot generated the requested modality, an error will be raised.

        Args:
            generated_outputs (`torch.Tensor` or `np.ndarray`):
                The output of the model `generate` function. The output is expected to be a tensor of shape `(batch_size, sequence_length)`
                or `(sequence_length,)`.
            skip_special_tokens (`bool`, *optional*, defaults to `True`):
                Whether or not to remove special tokens in the output. Argument passed to the tokenizer's `batch_decode` method.
            generation_mode (`str`, *optional*):
                Generation mode indicated which modality to output and can be one of `["text", "image", "audio"]`.
            **kwargs:
                Additional arguments to be passed to the tokenizer's `batch_decode method`.

        Returns:
            `list[Inion[str, np.ndarray]]`: The decoded text or generated audio.
        """
        if generation_mode is None or generation_mode == "text":
            return self.post_process_image_text_to_text(
                generated_outputs, skip_special_tokens=skip_special_tokens, **kwargs
            )

        elif generation_mode == "audio":
            # model supports only bs=1, so we will never get several audio outputs
            audio = generated_outputs[1].reshape(-1).detach().cpu().numpy()
            return [audio]

        else:
            raise ValueError(
                f"{self.__class__.__name__} got an unexpected generation_mode={generation_mode}. Supported options are only `text` and `audio"
            )

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        feature_extractor_input_names = self.feature_extractor.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        video_processor_input_names = self.video_processor.model_input_names
        return list(
            dict.fromkeys(
                tokenizer_input_names
                + feature_extractor_input_names
                + image_processor_input_names
                + video_processor_input_names
                + ["feature_attention_mask"]
                + ["video_second_per_grid"]
            )
        )


__all__ = ["Qwen2_5OmniProcessor", "Qwen2_5OmniProcessorStreamState"]
