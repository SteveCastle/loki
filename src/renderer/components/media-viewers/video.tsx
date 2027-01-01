import React, { useEffect, useContext, useState, useRef } from 'react';

import { useSelector } from '@xstate/react';
import { useQuery } from '@tanstack/react-query';
import { GlobalStateContext } from '../../state';
import { ScaleModeOption, clampVolume } from 'settings';
import Skeleton, { SkeletonTheme } from 'react-loading-skeleton';
import type HlsType from 'hls.js';
import { mediaUrl, hlsUrl, playableVideo, fetchMediaPreview as platformFetchMediaPreview, findSubtitle, searchPreviewUrl, reportThumbnailAccess } from '../../platform';
import { toVttString, vttBlobUrl } from './subtitle-loader';
import { useVisibilityLoader } from '../../hooks/useVisibilityLoader';
import { estimateFrameRate } from '../../video-frame';
import { loopedBack } from '../../video-loop';
import { useThumbnailRevision } from '../../thumbnail-revision';
import { previewSeconds } from '../../context-selection';

import './video.css';
import './sizing.css';
import { Image } from './image';

type Props = {
  path: string;
  scaleMode?: ScaleModeOption;
  settable?: boolean;
  coverSize?: { width: number; height: number };
  playSound?: boolean;
  volume?: number;
  handleLoad?: React.ReactEventHandler<HTMLImageElement | HTMLVideoElement>;
  showControls?: boolean;
  mediaRef?: React.RefObject<HTMLVideoElement>;
  initialTimestamp?: number;
  startTime?: number;
  isMoment?: boolean;
  frameMatch?: boolean;
  orientation: 'portrait' | 'landscape' | 'unknown';
  onTimestampChange?: (timestamp: number) => void;
  cache?: 'thumbnail_path_1200' | 'thumbnail_path_600' | false;
  version?: number;
  /** Delay loading by ms to prevent loading during fast scroll (0 = no delay) */
  loadDelay?: number;
  useHLS?: boolean;
};

const fetchMediaPreview =
  (
    item: string,
    cache: 'thumbnail_path_1200' | 'thumbnail_path_600' | false,
    timeStamp: number,
    searchPreview: boolean
  ) =>
  async ({ signal }: { signal?: AbortSignal }): Promise<string | null> => {
    const path = await platformFetchMediaPreview(
      item,
      cache,
      timeStamp,
      signal,
      searchPreview || undefined
    );
    return path;
  };

function shallowEqualPlayer<T extends Record<string, unknown>>(a: T, b: T) {
  for (const k in a) if (a[k] !== b[k]) return false;
  return true;
}

// return true if the input is a valid value for currentTime
function validateCurrentTime(currentTime: number) {
  return !isNaN(currentTime) && currentTime >= 0 && currentTime !== Infinity;
}

export function Video({
  path,
  settable = false,
  playSound = false,
  volume = 1.0,
  scaleMode,
  handleLoad,
  mediaRef,
  showControls = false,
  initialTimestamp = 0,
  startTime: requestedTime,
  isMoment = false,
  frameMatch = false,
  coverSize = { width: 0, height: 0 },
  orientation = 'unknown',
  onTimestampChange = () => {
    return;
  },
  cache = false,
  version = 0,
  loadDelay = 0,
  useHLS = false,
}: Props) {
  const { libraryService } = useContext(GlobalStateContext);
  // Pick fields with a shallow compare: videoPlayer is a new object on every
  // SET_ACTUAL_VIDEO_TIME (~4 Hz), which re-rendered every mounted <Video>
  // (list thumbnails included) while anything played.
  const { timeStamp, loopLength, loopStartTime, playing, playbackRate } =
    useSelector(
      libraryService,
      (state) => {
        const vp = state.context.videoPlayer;
        return {
          timeStamp: vp.timeStamp,
          loopLength: vp.loopLength,
          loopStartTime: vp.loopStartTime,
          playing: vp.playing,
          playbackRate: vp.playbackRate,
        };
      },
      shallowEqualPlayer
    );

  const eventId = useSelector(
    libraryService,
    (state) => state.context.videoPlayer.eventId
  );

  const availableSubtitle = useSelector(
    libraryService,
    (state) => state.context.availableSubtitle
  );
  const subtitlesEnabled = useSelector(
    libraryService,
    (state) => state.context.settings.subtitlesEnabled
  );
  const selectedAudioTrackIndex = useSelector(
    libraryService,
    (state) => state.context.selectedAudioTrackIndex
  );

  // Delay loading to prevent loading videos that are quickly scrolled past (list mode)
  // When loadDelay is 0, load immediately (detail view)
  const shouldLoad = useVisibilityLoader(loadDelay);

  // The thumbnail API uses 0 for midpoint and -1 for the first frame.
  const seconds = previewSeconds(requestedTime, isMoment);
  const startTime = seconds ?? 0;
  const previewTime = seconds === 0 ? -1 : startTime;
  const revision = useThumbnailRevision(cache ? path : '') || version;
  const [retryVersion, setRetryVersion] = useState(0);
  const retrying = useRef(false);
  const previewVersion = cache ? Math.max(revision, retryVersion) : revision;
  const directUrl = cache && isMoment
    ? searchPreviewUrl?.(path, cache, previewTime, previewVersion)
    : undefined;
  const { data: previewPath, isLoading, isFetched, isError } = useQuery<string | null, Error>(
    ['media', 'preview', path, cache, previewTime, previewVersion, isMoment],
    fetchMediaPreview(path, cache, previewTime, isMoment),
    {
      enabled: shouldLoad && !!cache && !directUrl,
      staleTime: 30000,
      retry: 3,
      retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 10000),
    }
  );

  useEffect(() => {
    retrying.current = false;
  }, [path, previewTime, revision]);

  const [error, setError] = useState<boolean>(false);
  // A video the browser couldn't decode is played from a converted copy. Only
  // the source changes: `path` stays the library's file for everything else.
  const [converting, setConverting] = useState(false);
  const [playablePath, setPlayablePath] = useState<string | null>(null);
  const [offer, setOffer] = useState<'error' | 'audio' | null>(null);
  const conversion = useRef<{ path: string; started: boolean } | null>(null);

  const cancelConversion = () => {
    const pending = conversion.current;
    conversion.current = null;
    if (pending?.started) playableVideo?.cancel(pending.path);
    setConverting(false);
    if (offer === 'error') setError(true);
    setOffer(null);
  };

  // A failed decode can reuse a cached copy. Only a click starts ffmpeg.
  const requestCopy = async (reason: 'error' | 'audio', start = false) => {
    if (!playableVideo || conversion.current) return;
    const request = { path, started: start };
    conversion.current = request;
    setConverting(start);
    const result = await (start ? playableVideo.open(path) : playableVideo.lookup(path))
      .catch(() => ({ status: 'failed' as const }));
    if (conversion.current !== request) return;
    conversion.current = null;
    setConverting(false);
    if (result.status === 'needed') {
      setOffer(reason);
      return;
    }
    setOffer(null);
    if (result.status === 'ready') setPlayablePath(result.path);
    else if (reason === 'error') setError(true);
  };
  const prevTimeRef = useRef<number>(0);
  const trackRef = useRef<HTMLTrackElement>(null);

  useEffect(() => {
    if (mediaRef && mediaRef.current && settable) {
      // if currentTime is greater than loopLength plus the loopStartTime, then we need to reset the currentTime to the loopStartTime
      if (
        loopLength > 0 &&
        mediaRef.current.currentTime > loopLength + loopStartTime
      ) {
        mediaRef.current.currentTime = loopStartTime;
      }
    }
  }, [mediaRef?.current?.currentTime, loopLength, loopStartTime]);

  useEffect(() => {
    setError(false);
    setConverting(false);
    setPlayablePath(null);
    setOffer(null);
    prevTimeRef.current = 0;
    return () => {
      // Moving on stops the work: a film nobody is waiting for would otherwise
      // keep the processor busy for minutes.
      const pending = conversion.current;
      conversion.current = null;
      if (pending?.started) playableVideo?.cancel(pending.path);
    };
  }, [path, previewVersion]);
  useEffect(() => {
    // Cached clips contain their own window around the requested time.
    // Only seek the original video using an absolute timestamp.
    if (cache) return;
    if (mediaRef && mediaRef.current && initialTimestamp) {
      mediaRef.current.currentTime = initialTimestamp;
    }
    if (mediaRef && mediaRef.current && seconds != null) {
      mediaRef.current.currentTime = startTime;
    }
  }, [initialTimestamp, startTime, cache, seconds]);

  useEffect(() => {
    if (mediaRef && mediaRef.current && settable) {
      mediaRef.current.currentTime = timeStamp;
    }
  }, [timeStamp, eventId, settable]);

  // if playing is true, play the video, if its false, pause the video
  useEffect(() => {
    if (mediaRef && mediaRef.current && settable) {
      if (playing) {
        mediaRef.current.play().catch((e) => {
          console.log('playback error', e);
        });
      } else {
        mediaRef.current.pause();
      }
    }
  }, [playing, settable]);

  useEffect(() => {
    if (!mediaRef || !mediaRef.current) return;
    const video = mediaRef.current;
    if (!video) return;

    const handleTimeUpdate = () => {
      if (mediaRef && mediaRef.current && settable) {
        const currentTime = mediaRef.current.currentTime;
        const duration = mediaRef.current.duration;
        const prevTime = prevTimeRef.current;

        // Detect loop: previous time was near the end, current time is near the start
        // Use a threshold of 1 second to account for timeupdate event timing
        if (loopedBack(prevTime, currentTime, duration)) {
          libraryService.send('VIDEO_LOOPED');
        }

        prevTimeRef.current = currentTime;

        libraryService.send('SET_ACTUAL_VIDEO_TIME', {
          timeStamp: currentTime,
          eventId,
        });
        if (onTimestampChange) {
          onTimestampChange(currentTime);
        }
      }
    };

    video.addEventListener('timeupdate', handleTimeUpdate);

    return () => {
      video.removeEventListener('timeupdate', handleTimeUpdate);
    };
  }, [onTimestampChange]);

  // Detect the video's frame rate from requestVideoFrameCallback cadence so the
  // controls can step a single frame. Runs only for the controlling (settable)
  // player. Resets to 0 (unknown) on path change, then dispatches once a stable
  // estimate emerges. If rVFC is unavailable or no stable estimate is reached,
  // frameRate stays 0 and the controls fall back to a 30fps step.
  useEffect(() => {
    const video = mediaRef?.current;
    if (!video || !settable) return;

    // Clear any stale frame rate carried over from the previous clip.
    libraryService.send('SET_VIDEO_FRAME_RATE', { frameRate: 0 });

    const rvfc = (video as any).requestVideoFrameCallback?.bind(video) as
      | ((cb: (now: number, metadata: any) => void) => number)
      | undefined;
    const cancelRvfc = (video as any).cancelVideoFrameCallback?.bind(video) as
      | ((handle: number) => void)
      | undefined;
    if (!rvfc) return; // Unsupported — leave frameRate 0.

    const samples: number[] = [];
    let handle: number | null = null;
    let done = false;

    const onFrame = (_now: number, metadata: any) => {
      if (done) return;
      if (typeof metadata?.mediaTime === 'number') {
        samples.push(metadata.mediaTime);
      }
      if (samples.length >= 8) {
        const fps = estimateFrameRate(samples);
        if (fps > 0) {
          libraryService.send('SET_VIDEO_FRAME_RATE', { frameRate: fps });
          done = true;
          return;
        }
        // Heavy looping/seeking produced only unusable deltas — keep a recent
        // window and keep sampling rather than growing unbounded.
        if (samples.length > 64) samples.splice(0, samples.length - 8);
      }
      handle = rvfc(onFrame);
    };
    handle = rvfc(onFrame);

    return () => {
      done = true;
      if (handle != null && cancelRvfc) cancelRvfc(handle);
    };
  }, [path, settable, libraryService]);

  // Audio tracks and subtitles belong to the detail player only: list
  // thumbnails reporting theirs reset the user's track choice and replaced
  // or cleared the detail video's subtitles while scrolling.
  useEffect(() => {
    const video = mediaRef?.current;
    if (!video || !settable) return;
    const handleMetadata = () => {
      const list = (video as any).audioTracks as
        | { length: number; [i: number]: any }
        | undefined;
      if (!list || typeof list.length !== 'number') {
        libraryService.send({ type: 'SET_AVAILABLE_AUDIO_TRACKS', tracks: [] });
        return;
      }
      const tracks: Array<{ id: string; label: string; language: string }> = [];
      for (let i = 0; i < list.length; i++) {
        const t = list[i];
        tracks.push({
          id: String(t.id ?? i),
          label: typeof t.label === 'string' && t.label ? t.label : `Track ${i + 1}`,
          language: typeof t.language === 'string' ? t.language : '',
        });
      }
      libraryService.send({ type: 'SET_AVAILABLE_AUDIO_TRACKS', tracks });
    };
    video.addEventListener('loadedmetadata', handleMetadata);
    // Some browsers fire only `loadeddata` reliably for already-cached files.
    video.addEventListener('loadeddata', handleMetadata);
    return () => {
      video.removeEventListener('loadedmetadata', handleMetadata);
      video.removeEventListener('loadeddata', handleMetadata);
    };
  }, [path, libraryService, settable]);

  useEffect(() => {
    const video = mediaRef?.current;
    if (!video || !settable) return;
    const list = (video as any).audioTracks as
      | { length: number; [i: number]: { enabled: boolean } }
      | undefined;
    if (!list || list.length < 2) return;
    for (let i = 0; i < list.length; i++) {
      list[i].enabled = i === selectedAudioTrackIndex;
    }
  }, [selectedAudioTrackIndex, settable]);

  useEffect(() => {
    if (!settable) return undefined;
    let revoked: string | null = null;
    let cancelled = false;
    findSubtitle(path)
      .then((sidecar) => {
        if (cancelled) return;
        if (!sidecar) {
          libraryService.send({ type: 'SET_AVAILABLE_SUBTITLE', subtitle: null });
          return;
        }
        const vtt = toVttString(sidecar.content, sidecar.ext);
        const url = vttBlobUrl(vtt);
        revoked = url;
        libraryService.send({
          type: 'SET_AVAILABLE_SUBTITLE',
          subtitle: { blobUrl: url, label: sidecar.ext.toUpperCase() },
        });
      })
      .catch(() => {
        if (cancelled) return;
        libraryService.send({ type: 'SET_AVAILABLE_SUBTITLE', subtitle: null });
      });
    return () => {
      cancelled = true;
      if (revoked) URL.revokeObjectURL(revoked);
      libraryService.send({ type: 'SET_AVAILABLE_SUBTITLE', subtitle: null });
    };
  }, [path, libraryService, settable]);

  useEffect(() => {
    const trackEl = trackRef.current;
    if (!trackEl || !trackEl.track) return;
    trackEl.track.mode = subtitlesEnabled ? 'showing' : 'hidden';
  }, [subtitlesEnabled, availableSubtitle]);

  // Constrain each cue's width via the WebVTT `size` property so long
  // captions wrap to a more readable line length. CSS can't reliably
  // constrain ::cue width — Chromium positions the per-cue display
  // elements absolutely and largely ignores parent padding for them.
  // Setting cue.size = 70 caps the cue at 70% of the video width
  // centered (default position=50, align=center), yielding ~35-45 chars
  // per line at typical caption font sizes.
  useEffect(() => {
    const trackEl = trackRef.current;
    if (!trackEl) return;
    const apply = () => {
      const cues = trackEl.track?.cues;
      if (!cues) return;
      for (let i = 0; i < cues.length; i++) {
        const cue = cues[i] as VTTCue;
        if (typeof cue.size === 'number') cue.size = 70;
      }
    };
    // Cues may already be loaded (track.readyState === 2) or still
    // loading — handle both.
    apply();
    trackEl.addEventListener('load', apply);
    return () => trackEl.removeEventListener('load', apply);
  }, [availableSubtitle]);

  // Apply volume setting to video element
  useEffect(() => {
    if (mediaRef && mediaRef.current) {
      mediaRef.current.volume = clampVolume(volume);
    }
  }, [volume]);

  // Apply the playback-speed setting. Keyed on `path` too so it re-applies when
  // a new clip mounts (a fresh element defaults back to 1x), and on the
  // converted copy, since changing the source resets the speed too.
  useEffect(() => {
    if (mediaRef && mediaRef.current && settable) {
      mediaRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, settable, path, playablePath]);

  const hlsRef = useRef<HlsType | null>(null);
  const [hlsFailed, setHlsFailed] = useState(false);
  const [hlsReady, setHlsReady] = useState(false);
  const [hlsGenerating, setHlsGenerating] = useState(false);
  const [hlsProgress, setHlsProgress] = useState<{ status: string; progress: number } | null>(null);
  const [hlsError, setHlsError] = useState<string | null>(null);
  const hlsManifestUrl = useRef<string | null>(null);
  const hlsPollCancel = useRef<(() => void) | null>(null);

  // Reset HLS state when path changes.
  useEffect(() => {
    hlsPollCancel.current?.();
    setHlsFailed(false);
    setHlsReady(false);
    setHlsGenerating(false);
    setHlsProgress(null);
    setHlsError(null);
    hlsManifestUrl.current = null;
  }, [path]);

  // Check if stream is already cached on mount (no generation triggered).
  const hlsActive = useHLS && !hlsFailed && hlsUrl && !cache;
  useEffect(() => {
    if (!hlsActive || hlsGenerating || hlsReady) return;

    let cancelled = false;
    // One-shot check: if server says "ready", skip the button.
    // Use check=true so the server does NOT start encoding — only reports cached/inflight status.
    fetch(hlsUrl!(path) + '&check=true', { method: 'GET' })
      .then((res) => res.ok ? res.json() : null)
      .then((data) => {
        if (cancelled || !data) return;
        if (data.status === 'ready') {
          hlsManifestUrl.current = data.url;
          setHlsReady(true);
        } else if (data.status === 'processing' || data.status === 'queued') {
          // Already generating (started by a previous session/request).
          setHlsGenerating(true);
          setHlsProgress({ status: data.status, progress: data.progress || 0 });
          startPolling();
        }
      })
      .catch(() => {});

    return () => { cancelled = true; };
  }, [hlsActive, path]);

  // Start polling for generation progress.
  const startPolling = () => {
    hlsPollCancel.current?.();
    let cancelled = false;
    let pollTimer: ReturnType<typeof setTimeout>;

    const poll = async () => {
      if (cancelled) return;
      try {
        const res = await fetch(hlsUrl!(path));
        if (!res.ok || cancelled) return;
        const data = await res.json();
        if (cancelled) return;

        if (data.status === 'ready') {
          hlsManifestUrl.current = data.url;
          setHlsProgress(null);
          setHlsGenerating(false);
          setHlsReady(true);
        } else if (data.status === 'processing' || data.status === 'queued') {
          setHlsProgress({ status: data.status, progress: data.progress || 0 });
          pollTimer = setTimeout(poll, 1000);
        } else if (data.status === 'error') {
          setHlsGenerating(false);
          setHlsError(data.error || 'Generation failed');
        }
      } catch {
        if (!cancelled) pollTimer = setTimeout(poll, 2000);
      }
    };

    poll();
    hlsPollCancel.current = () => {
      cancelled = true;
      clearTimeout(pollTimer);
    };
  };

  // User clicks "Generate Stream" — fire the first request to kick off generation, then poll.
  const handleGenerateHLS = () => {
    if (!hlsUrl) return;
    setHlsGenerating(true);
    setHlsError(null);
    setHlsProgress(null);

    fetch(hlsUrl(path))
      .then((res) => res.ok ? res.json() : null)
      .then((data) => {
        if (!data) return;
        if (data.status === 'ready') {
          hlsManifestUrl.current = data.url;
          setHlsGenerating(false);
          setHlsReady(true);
        } else {
          setHlsProgress({ status: data.status, progress: data.progress || 0 });
          startPolling();
        }
      })
      .catch(() => {
        setHlsGenerating(false);
        setHlsError('Network error');
      });
  };

  // Once HLS is ready and the <video> element is mounted, attach hls.js.
  //
  // hls.js is loaded on demand, not imported at the top of this file. It is by
  // far the largest dependency in the renderer (~2.5MB of source), and it is
  // dead weight for almost every launch: HLS playback only exists in web mode
  // against the media server (hlsUrl is null in Electron) and is opt-in even
  // there. Statically imported, every cold start paid to parse and evaluate it
  // before the app could paint the file the user opened.
  useEffect(() => {
    if (!hlsReady || !mediaRef?.current || !hlsManifestUrl.current) return;

    const video = mediaRef.current;
    const url = hlsManifestUrl.current;
    let cancelled = false;

    // Prefer hls.js over the element's built-in HLS player. Chrome has
    // answered "maybe" to canPlayType('application/vnd.apple.mpegurl') since
    // 147, but its native player fails on desktop: it parses the playlist
    // (so the duration shows) and never decodes a frame. See
    // https://github.com/video-dev/hls.js/issues/7827. Native src is only the
    // right choice where MSE is missing altogether (iOS Safari).
    import('hls.js')
      .then(({ default: Hls }) => {
        if (cancelled) return;
        if (!Hls.isSupported()) {
          if (video.canPlayType('application/vnd.apple.mpegurl')) {
            video.src = url;
          } else {
            setHlsFailed(true);
          }
          return;
        }
        const hls: HlsType = new Hls({ enableWorker: true });
        hlsRef.current = hls;
        hls.loadSource(url);
        hls.attachMedia(video);
        hls.on(Hls.Events.MANIFEST_PARSED, () => {
          video.play().catch(() => {});
        });
        hls.on(Hls.Events.ERROR, (_event, errData) => {
          if (errData.fatal) {
            console.log('hls.js fatal error:', errData.type, errData.details);
            hls.destroy();
            hlsRef.current = null;
            setHlsFailed(true);
          }
        });
      })
      .catch(() => {
        if (!cancelled) setHlsFailed(true);
      });

    return () => {
      cancelled = true;
      if (hlsRef.current) {
        hlsRef.current.destroy();
        hlsRef.current = null;
      }
    };
  }, [hlsReady, mediaRef]);

  // HLS UI states — shown instead of the <video> element until ready.
  if (hlsActive && !hlsReady) {
    // Generating: show progress bar.
    if (hlsGenerating) {
      const pct = hlsProgress ? Math.round(hlsProgress.progress * 100) : 0;
      const label = !hlsProgress
        ? 'Starting...'
        : hlsProgress.status === 'queued'
        ? 'Queued...'
        : `Processing${pct > 0 ? ` ${pct}%` : '...'}`;
      return (
        <div className="Video" style={{
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          flexDirection: 'column', gap: '8px', color: '#aaa', fontSize: '14px',
        }}>
          <div>{label}</div>
          {hlsProgress && hlsProgress.status === 'processing' && (
            <div style={{
              width: '200px', height: '4px', background: '#333',
              borderRadius: '2px', overflow: 'hidden',
            }}>
              <div style={{
                width: `${pct}%`, height: '100%', background: '#888',
                transition: 'width 0.5s ease',
              }} />
            </div>
          )}
        </div>
      );
    }

    // Error: show message with retry button.
    if (hlsError) {
      return (
        <div className="Video" style={{
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          flexDirection: 'column', gap: '8px', color: '#aaa', fontSize: '14px',
        }}>
          <div>Stream generation failed</div>
          <div style={{ fontSize: '12px', color: '#777' }}>{hlsError}</div>
          <button
            onClick={handleGenerateHLS}
            style={{
              marginTop: '4px', padding: '6px 16px', background: '#333',
              color: '#ccc', border: '1px solid #555', borderRadius: '4px',
              cursor: 'pointer', fontSize: '13px',
            }}
          >
            Retry
          </button>
        </div>
      );
    }

    // Idle: show generate button.
    return (
      <div className="Video" style={{
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        flexDirection: 'column', gap: '8px', color: '#aaa', fontSize: '14px',
      }}>
        <button
          onClick={handleGenerateHLS}
          style={{
            padding: '8px 20px', background: '#333', color: '#ccc',
            border: '1px solid #555', borderRadius: '4px',
            cursor: 'pointer', fontSize: '13px',
          }}
        >
          Generate HLS Stream
        </button>
      </div>
    );
  }

  if (cache && isMoment && (error || (isError && isFetched))) {
    // A missing search preview doesn't imply that the original is missing.
    return <div className="ThumnailLoader">Preview unavailable</div>;
  }

  if (error) {
    console.log('video error:', error);
    return (
      <Image
        path={path}
        scaleMode={scaleMode}
        coverSize={coverSize}
        handleLoad={handleLoad}
        orientation={orientation}
        cache={cache}
        overRideCache={!cache}
      />
    );
  }

  if (!cache) {
    // Wait for visibility delay before loading video
    if (!shouldLoad) {
      return (
        <div className="ThumnailLoader">
          <div className="loading-bar">
            <SkeletonTheme baseColor="#202020" highlightColor="#444">
              <Skeleton />
            </SkeletonTheme>
          </div>
        </div>
      );
    }

    return (
      <>
        {offer && (
          <div className="VideoConverting" onClick={(event) => event.stopPropagation()}>
            {converting ? (
              <>
                <span role="status">Converting video for playback…</span>
                <progress aria-label="Converting video" />
              </>
            ) : (
              <>
                <span>{offer === 'audio' ? 'This video loaded without a picture.' : 'This video could not play.'}</span>
                <small>Make a cached MP4 copy. The original stays unchanged.</small>
                <button type="button" onClick={() => requestCopy(offer, true)}>
                  Convert for playback
                </button>
              </>
            )}
            <button type="button" onClick={cancelConversion}>
              {converting ? 'Cancel conversion' : 'Dismiss'}
            </button>
          </div>
        )}
        <video
          style={
            scaleMode === 'cover' && coverSize.height && coverSize.width
              ? { height: coverSize.height, width: coverSize.width }
              : typeof scaleMode === 'number'
              ? { height: `${scaleMode}%` }
              : {}
          }
          ref={mediaRef}
          className={`Video ${scaleMode} ${orientation}`}
          onLoadedData={(e) => {
            // Undecodable video beside sound the browser knows plays as sound
            // alone, with no error. A file that only has sound looks the same;
            // there is nothing to convert in it, so it just keeps playing.
            if (settable && !playablePath && e.currentTarget.videoWidth === 0) {
              void requestCopy('audio');
            }
            if (
              mediaRef &&
              mediaRef.current &&
              initialTimestamp &&
              seconds == null
            ) {
              mediaRef.current.currentTime = validateCurrentTime(
                e.currentTarget.duration * initialTimestamp
              )
                ? e.currentTarget.duration * initialTimestamp
                : 0;
            }
            if (mediaRef && mediaRef.current && seconds != null) {
              mediaRef.current.currentTime = startTime;
            }

            handleLoad && handleLoad(e);
          }}
          onError={(err) => {
            console.log('video error:', err.currentTarget?.error?.code);
            if (hlsActive && hlsReady) {
              // The HLS stream (native or hls.js-fed) failed to decode —
              // drop back to direct playback instead of the image fallback.
              hlsRef.current?.destroy();
              hlsRef.current = null;
              setHlsFailed(true);
              return;
            }
            // Only for the main player: a list without thumbnails would
            // convert every video scrolled past. One try per video: a copy
            // that fails as well has nothing left to fall back on.
            if (settable && playableVideo && !playablePath) {
              void requestCopy('error');
              return;
            }
            setError(true);
          }}
          onDoubleClick={(e) => {
            e.preventDefault();
          }}
          muted={!playSound}
          src={
            hlsActive && hlsReady
              ? undefined
              : mediaUrl(playablePath ?? path, version)
          }
          controls={showControls}
          controlsList={'nodownload nofullscreen'}
          autoPlay
          loop={!hlsActive}
        >
          {settable && availableSubtitle && (
            <track
              ref={trackRef}
              kind="subtitles"
              src={availableSubtitle.blobUrl}
              label={availableSubtitle.label}
              default={subtitlesEnabled}
            />
          )}
        </video>
      </>
    );
  }

  // Thumbnail generation failed after retries — fall back to static image display
  if (cache && isError && isFetched) {
    return (
      <Image
        path={path}
        scaleMode={scaleMode}
        coverSize={coverSize}
        handleLoad={handleLoad}
        orientation={orientation}
        cache={false}
        overRideCache={true}
      />
    );
  }

  const src = directUrl ?? (previewPath ? mediaUrl(previewPath, previewVersion) : null);
  if (!shouldLoad || (!directUrl && isLoading && !isFetched) || !src) {
    // In cached mode: show skeleton while loading, while fetching,
    // or when thumbnail is not yet available — never fall back to
    // the original file path which may be on slow network storage.
    return (
      <div className="ThumnailLoader">
        <div className="loading-bar">
          <SkeletonTheme baseColor="#202020" highlightColor="#444">
            <Skeleton />
          </SkeletonTheme>
        </div>
      </div>
    );
  }

  return (
    <video
      key={`${path}-${initialTimestamp}-${startTime}-${frameMatch}`}
      style={
        scaleMode === 'cover' && coverSize.height && coverSize.width
          ? { height: coverSize.height, width: coverSize.width }
          : typeof scaleMode === 'number'
          ? { height: `${scaleMode}%` }
          : {}
      }
      ref={mediaRef}
      className={`Video ${scaleMode} ${orientation}`}
      onLoadedMetadata={(e) => {
        // The cached four-second loop starts up to two seconds before
        // the match. Begin near the scored frame, then loop as usual.
        if (!frameMatch || !startTime) return;
        const video = e.currentTarget;
        if (Number.isFinite(video.duration) && video.duration > 0) {
          video.currentTime = Math.min(startTime, 2, Math.max(0, video.duration - 0.04));
        }
      }}
      onLoadedData={(e) => {
        retrying.current = false;
        reportThumbnailAccess?.(path, cache, previewTime, isMoment);
        handleLoad && handleLoad(e);
      }}
      onError={(err) => {
        // A temporary file may have expired while this tile was mounted.
        // Resolve it once more and bypass the browser's cached response.
        if (!retrying.current) {
          retrying.current = true;
          setRetryVersion(Math.max(Date.now(), previewVersion + 1));
          return;
        }
        console.log('video error:', err.currentTarget?.error?.code, src);

        setError(true);
      }}
      onDoubleClick={(e) => {
        e.preventDefault();
      }}
      muted={!playSound}
      src={src}
      controls={false}
      controlsList={'nodownload nofullscreen'}
      autoPlay
      loop
    />
  );
}
