package main

import (
	"container/list"
	"context"
	"errors"
	"sync"

	"github.com/stevecastle/shrike/thumbcache"
)

// One waiting list per priority, FIFO within a priority. Limit background
// work to one encoder, so a maintenance job can't fill the visible lane.
type previewQueue struct {
	mu                                 sync.Mutex
	queues                             [3][4]list.List
	sequence                           uint64
	running, video, background, remote int
	flights                            map[thumbcache.Key]*previewFlight
}
type previewFlight struct {
	key           thumbcache.Key
	priority      int
	video, remote bool
	node          *list.Element
	seq           uint64
	ready         chan struct{}
	done          chan struct{}
}

const (
	previewVisible = iota
	previewExplicit
	previewBackground
)

var errPreviewOverload = errors.New("preview queue full, retry later")

// Independent lanes for local/remote photos and videos avoid walking a
// backlog of thousands of videos whenever a photo slot becomes available.
func (q *previewQueue) lane(f *previewFlight) *list.List {
	i := 0
	if f.video {
		i++
	}
	if f.remote {
		i += 2
	}
	return &q.queues[f.priority][i]
}

func (q *previewQueue) dispatch() {
	for priority := range q.queues {
		for q.running < 6 {
			if priority == previewBackground && q.background > 0 {
				return
			}
			var best *previewFlight
			for i := range q.queues[priority] {
				front := q.queues[priority][i].Front()
				if front == nil {
					continue
				}
				f := front.Value.(*previewFlight)
				if f.video && q.video >= 3 || f.remote && q.remote >= 2 {
					continue
				}
				if best == nil || f.seq < best.seq {
					best = f
				}
			}
			if best == nil {
				break
			}
			q.lane(best).Remove(best.node)
			best.node = nil
			q.running++
			if best.video {
				q.video++
			}
			if best.remote {
				q.remote++
			}
			if priority == previewBackground {
				q.background++
			}
			close(best.ready)
		}
	}
}

func (q *previewQueue) finish(f *previewFlight) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if f.node != nil {
		q.lane(f).Remove(f.node)
	} else {
		q.running--
		if f.video {
			q.video--
		}
		if f.remote {
			q.remote--
		}
		if f.priority == previewBackground {
			q.background--
		}
	}
	delete(q.flights, f.key)
	close(f.done)
	q.dispatch()
}

// Waiters recheck storage after the leader finishes. A cancelled leader
// never publishes its failure as the result for other callers.
func (q *previewQueue) acquire(ctx context.Context, key thumbcache.Key, priority int, remote bool) (*previewFlight, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	q.mu.Lock()
	if q.flights == nil {
		q.flights = make(map[thumbcache.Key]*previewFlight)
	}
	if f := q.flights[key]; f != nil {
		if f.node != nil && priority < f.priority {
			q.lane(f).Remove(f.node)
			f.priority = priority
			q.sequence++
			f.seq = q.sequence
			f.node = q.lane(f).PushBack(f)
			q.dispatch()
		}
		q.mu.Unlock()
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-f.done:
			return nil, nil
		}
	}
	if len(q.flights) >= 2048 {
		q.mu.Unlock()
		return nil, errPreviewOverload
	}
	f := &previewFlight{key: key, priority: priority, video: key.Profile[0] == 'v', remote: remote, ready: make(chan struct{}), done: make(chan struct{})}
	q.flights[key] = f
	q.sequence++
	f.seq = q.sequence
	f.node = q.lane(f).PushBack(f)
	q.dispatch()
	q.mu.Unlock()
	select {
	case <-ctx.Done():
		q.finish(f)
		return nil, ctx.Err()
	case <-f.ready:
		return f, nil
	}
}
