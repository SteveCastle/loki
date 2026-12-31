package jobqueue

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	"github.com/stevecastle/shrike/renderer"
	"github.com/stevecastle/shrike/stream"
)

// JobState represents the current state of a job in the queue.
type JobState int

type SerialziedEvent struct {
	UpdateType string `json:"updateType"`
	Job        Job    `json:"job"`
	HTML       string `json:"html"`
}

const (
	StatePending JobState = iota
	StateInProgress
	StateCompleted
	StateCancelled
	StateError
	StatePaused
)

// maxJobResumes bounds how many times an interrupted (still-in-progress at
// startup) job is auto-resumed before it is failed. One retry survives a
// benign restart mid-job; a job that keeps killing the server (OOM) then
// fails instead of crashlooping forever.
const maxJobResumes = 1

// ErrPaused is returned by task functions that stopped at a pause point in
// response to RequestPause. The runner translates it into PauseJob rather
// than treating it as a failure. All per-item work completed before the pause
// point has already been committed, so a paused job can be resumed (or
// cancelled) without losing progress.
var ErrPaused = errors.New("job paused")

func (s JobState) String() string {
	switch s {
	case StatePending:
		return "Pending"
	case StateInProgress:
		return "InProgress"
	case StateCompleted:
		return "Completed"
	case StateCancelled:
		return "Cancelled"
	case StateError:
		return "Error"
	case StatePaused:
		return "Paused"
	default:
		return "Unknown"
	}
}

// MarshalJSON serializes JobState as a lowercase string for JSON.
func (s JobState) MarshalJSON() ([]byte, error) {
	var str string
	switch s {
	case StatePending:
		str = "pending"
	case StateInProgress:
		str = "in_progress"
	case StateCompleted:
		str = "completed"
	case StateCancelled:
		str = "cancelled"
	case StateError:
		str = "error"
	case StatePaused:
		str = "paused"
	default:
		str = "unknown"
	}
	return json.Marshal(str)
}

// UnmarshalJSON deserializes JobState from a string.
func (s *JobState) UnmarshalJSON(data []byte) error {
	var str string
	if err := json.Unmarshal(data, &str); err != nil {
		return err
	}

	switch str {
	case "pending":
		*s = StatePending
	case "in_progress":
		*s = StateInProgress
	case "completed":
		*s = StateCompleted
	case "cancelled":
		*s = StateCancelled
	case "error":
		*s = StateError
	case "paused":
		*s = StatePaused
	default:
		*s = StatePending
	}
	return nil
}

// Job represents an individual task in the queue.
type Job struct {
	ID            string   `json:"id"` // Unique identifier for the job
	Command       string   `json:"command"`
	Arguments     []string `json:"arguments"`
	Input         string   `json:"input"`
	OriginalInput string   `json:"original_input"`
	Host          string   `json:"host"`
	// Resources are ADDITIONAL concurrency buckets this job occupies besides
	// Host — one per machine resource its work actually consumes (e.g. a
	// combined job running embed+faces ops holds those buckets too, plus the
	// shared local-compute slot). A job is only claimed when EVERY bucket has
	// capacity, and it counts against all of them while running.
	Resources    []string           `json:"resources"`
	Stdout       []string           `json:"-"`
	StdoutRaw    io.Reader          `json:"-"` // Raw stdout stream
	StdIn        io.Reader          `json:"-"`
	Dependencies []string           `json:"dependencies"` // IDs of jobs that must complete before this one
	State        JobState           `json:"state"`
	Ctx          context.Context    `json:"-"`
	Cancel       context.CancelFunc `json:"-"`
	// cancelHold: the job was cancelled while running and still holds its
	// host/resource buckets until its task actually returns (see
	// ReleaseCancelled).
	cancelHold bool
	// preemptPause: a pause stopped this run mid-task (its context was
	// cancelled); when the task returns the runner parks it as Paused instead
	// of Cancelled, and the job gets a fresh context for its resume.
	preemptPause bool
	// PauseRequested is true between a pause request and the job actually
	// parking (or finishing), so UIs can show "Pausing…".
	PauseRequested bool `json:"pause_requested,omitempty"`

	// Timestamps for various states. Run tracking:
	//   CreatedAt   — queued.
	//   StartedAt   — FIRST time the job began running (claimed). Kept through
	//                 pause/resume and server restarts, so it marks the start
	//                 of the run as a whole; zero for a job that never ran.
	//   ClaimedAt   — the CURRENT run segment's claim (reset on resume and at
	//                 startup), so it is not a reliable start time.
	//   CompletedAt — when the job reached ANY terminal state (completed,
	//                 error, cancelled); the run's end time. The state says
	//                 how it ended. ErroredAt is kept for compatibility.
	// The JSON also carries a derived duration_ms (see MarshalJSON).
	CreatedAt   time.Time `json:"created_at"`
	StartedAt   time.Time `json:"started_at"`
	ClaimedAt   time.Time `json:"claimed_at"`
	CompletedAt time.Time `json:"completed_at"`
	ErroredAt   time.Time `json:"errored_at"`

	// Workflow chaining
	OutputFiles []string `json:"output_files"` // File paths registered for downstream consumption
	SourceFiles []string `json:"source_files"` // Parallel to OutputFiles: the original source for each output
	WorkflowID  string   `json:"workflow_id"`  // Non-empty when job is part of a workflow
	// WorkflowName is the saved workflow's name, filled in by GET /jobs/list
	// for the clients that group a run's jobs. Not stored.
	WorkflowName string `json:"workflow_name,omitempty"`

	// Graph workflows (see bindings.go). Bindings route upstream outputs and
	// fixed values into this job's input and options at claim time; when set
	// they replace the legacy "append every dependency's outputs to the input".
	// Final says where the result goes: FinalKeep, FinalTemp, or "" for the
	// legacy rule (final when nothing depends on the job).
	Bindings []InputBinding `json:"bindings,omitempty"`
	Final    string         `json:"final,omitempty"`
	// OutputValues are the job's named text results (a written prompt, a
	// description): what its text output ports carry to the next node.
	OutputValues map[string]string `json:"output_values,omitempty"`

	// Item-level progress. Total is set once the job's input/query resolves to
	// a concrete item list; Done advances as items finish (including skips).
	// Both survive restarts so a resumed job renders where it left off.
	ProgressDone  int `json:"progress_done"`
	ProgressTotal int `json:"progress_total"`

	// InterruptCount is how many times this job was found still in-progress
	// at server startup (i.e. its runner process died without finishing —
	// crash, OOM, or an unclean shutdown). Capped auto-resume uses it to
	// stop a "poison" job (e.g. one that OOMs the pod) from crashlooping
	// the server forever: after maxJobResumes it is failed instead.
	InterruptCount int `json:"interrupt_count"`

	// Throttling bookkeeping for progress broadcasts/persists (not serialized).
	lastProgressBroadcast time.Time
	lastProgressPersist   time.Time
}

// IsTerminal reports whether the state is final (completed, error,
// cancelled). Paused is not terminal: a paused job can be resumed.
func (s JobState) IsTerminal() bool {
	return s == StateCompleted || s == StateError || s == StateCancelled
}

// RunDuration is the wall-clock time from StartedAt to CompletedAt (pauses
// and restarts in between included). ok is false while the job has not both
// started and ended — a running job's elapsed time is computed by the UI
// from started_at instead.
func (j *Job) RunDuration() (d time.Duration, ok bool) {
	if j.StartedAt.IsZero() || j.CompletedAt.IsZero() {
		return 0, false
	}
	d = j.CompletedAt.Sub(j.StartedAt)
	if d < 0 {
		d = 0
	}
	return d, true
}

// markStarted stamps StartedAt on the job's first claim only.
func (j *Job) markStarted(now time.Time) {
	j.ClaimedAt = now
	if j.StartedAt.IsZero() {
		j.StartedAt = now
	}
}

// markEnded stamps the end of the run on a terminal transition.
func (j *Job) markEnded(now time.Time) {
	j.CompletedAt = now
}

// jobJSON breaks the MarshalJSON recursion.
type jobJSON Job

// MarshalJSON adds the derived duration_ms (milliseconds from started_at to
// completed_at; null until the job has both started and ended).
func (j Job) MarshalJSON() ([]byte, error) {
	var dur *int64
	if d, ok := j.RunDuration(); ok {
		ms := d.Milliseconds()
		dur = &ms
	}
	return json.Marshal(struct {
		jobJSON
		DurationMs *int64 `json:"duration_ms"`
	}{jobJSON(j), dur})
}

type WorkflowTask struct {
	ID           string   `json:"id"` // Internal ID for linking dependencies
	Command      string   `json:"command"`
	Arguments    []string `json:"arguments"`
	Input        string   `json:"input"`
	Dependencies []string `json:"dependencies"` // IDs of other tasks in this workflow
	PosX         float64  `json:"pos_x,omitempty"`
	PosY         float64  `json:"pos_y,omitempty"`
	// Set by the graph compiler (see InputBinding and Job.Final).
	Bindings []InputBinding `json:"bindings,omitempty"`
	Final    string         `json:"final,omitempty"`
}

// jobGraph is the jobs.graph column: a graph job's routing.
type jobGraph struct {
	Bindings []InputBinding    `json:"bindings,omitempty"`
	Final    string            `json:"final,omitempty"`
	Values   map[string]string `json:"values,omitempty"`
}

type Workflow struct {
	Tasks      []WorkflowTask `json:"tasks"`
	WorkflowID string         `json:"workflow_id"`
}

// Queue is a thread-safe structure that manages Jobs with dependencies.
type Queue struct {
	mu            sync.Mutex
	Jobs          map[string]*Job
	JobOrder      []string // Keep track of the order in which jobs are added
	Signal        chan string
	Db            *sql.DB // Database connection for persistence
	HostLimits    map[string]int
	RunningCounts map[string]int
	// pauseRequests holds job IDs asked to pause. Task item loops poll
	// PauseRequested between items and stop gracefully (returning ErrPaused)
	// so the current item's writes always land before the job parks.
	pauseRequests map[string]struct{}
	// Path→job index for ACTIVE jobs (see items.go). jobItems maps job ID to
	// its normalized item keys; pathJobs is the reverse. Lazily initialized.
	jobItems map[string][]string
	pathJobs map[string]map[string]struct{}

	// firstPending is a low-water mark into JobOrder: every job before it
	// is known not to be Pending, so ClaimJob skips the finished history
	// instead of walking all of it on every claim (each job completion
	// claims the next). Jobs only become Pending by being appended, except
	// ResumeJob and removals, which reset it.
	firstPending int

	// Deferred persistence of appended stdout/outputs (see persist.go).
	dirty     map[string]struct{}
	lastSaved map[string]time.Time
	flushStop chan struct{}
	flushDone chan struct{}
	closeOnce sync.Once
}

// NewQueue initializes and returns a new Queue.
func NewQueue() *Queue {
	return &Queue{
		Jobs:          make(map[string]*Job),
		Signal:        make(chan string, 100),
		HostLimits:    make(map[string]int),
		RunningCounts: make(map[string]int),
		pauseRequests: make(map[string]struct{}),
	}
}

// NewQueueWithDB initializes and returns a new Queue with database support.
func NewQueueWithDB(db *sql.DB) *Queue {
	q := &Queue{
		Jobs:          make(map[string]*Job),
		Signal:        make(chan string, 100),
		Db:            db,
		HostLimits:    make(map[string]int),
		RunningCounts: make(map[string]int),
		pauseRequests: make(map[string]struct{}),
	}

	// Create the jobs table if it doesn't exist
	if err := q.createJobsTable(); err != nil {
		log.Printf("Failed to create jobs table: %v", err)
	}

	if err := q.createWorkflowsTable(); err != nil {
		log.Printf("Failed to create workflows table: %v", err)
	}

	// Load existing jobs from database
	if err := q.loadJobsFromDB(); err != nil {
		log.Printf("Failed to load jobs from database: %v", err)
	}
	q.startFlusher()

	return q
}

// createJobsTable creates the jobs table if it doesn't exist
func (q *Queue) createJobsTable() error {
	query := `
	CREATE TABLE IF NOT EXISTS jobs (
		id TEXT PRIMARY KEY,
		command TEXT NOT NULL,
		arguments TEXT, -- JSON array
		input TEXT,
		original_input TEXT,
		host TEXT,
		stdout TEXT, -- JSON array
		dependencies TEXT, -- JSON array
		state INTEGER NOT NULL,
		created_at DATETIME NOT NULL,
		claimed_at DATETIME,
		completed_at DATETIME,
		errored_at DATETIME,
		job_order_position INTEGER
	)`

	_, err := q.Db.Exec(query)
	if err != nil {
		return err
	}

	// Try to add host column if it doesn't exist (migration)
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN host TEXT")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN original_input TEXT")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN output_files TEXT")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN source_files TEXT")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN workflow_id TEXT")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN progress_done INTEGER")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN progress_total INTEGER")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN resources TEXT")
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN interrupt_count INTEGER")
	// Run start (first claim). NULL on rows written before it existed; the
	// loader falls back to claimed_at for those (no backfill UPDATE needed).
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN started_at DATETIME")
	// Graph workflow routing: JSON {"bindings":[...],"final":"keep|temp"}; NULL for ordinary jobs.
	_, _ = q.Db.Exec("ALTER TABLE jobs ADD COLUMN graph TEXT")

	return nil
}

// saveJobToDB saves a single job to the database
func (q *Queue) saveJobToDB(job *Job) error {
	if q.Db == nil {
		return nil // No database connection
	}

	// Serialize arrays to JSON
	argumentsJSON, _ := json.Marshal(job.Arguments)
	stdoutJSON, _ := json.Marshal(job.Stdout)
	dependenciesJSON, _ := json.Marshal(job.Dependencies)
	outputFilesJSON, _ := json.Marshal(job.OutputFiles)
	sourceFilesJSON, _ := json.Marshal(job.SourceFiles)
	resourcesJSON, _ := json.Marshal(job.Resources)
	var graphJSON any
	if len(job.Bindings) > 0 || job.Final != "" || len(job.OutputValues) > 0 {
		b, _ := json.Marshal(jobGraph{Bindings: job.Bindings, Final: job.Final, Values: job.OutputValues})
		graphJSON = string(b)
	}

	// Find position in job order
	position := -1
	for i, id := range q.JobOrder {
		if id == job.ID {
			position = i
			break
		}
	}

	query := `
	INSERT OR REPLACE INTO jobs (
		id, command, arguments, input, original_input, host, stdout, dependencies, state,
		created_at, claimed_at, completed_at, errored_at, job_order_position,
		output_files, source_files, workflow_id, progress_done, progress_total, resources,
		interrupt_count, started_at, graph
	) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`

	_, err := q.Db.Exec(query,
		job.ID,
		job.Command,
		string(argumentsJSON),
		job.Input,
		job.OriginalInput,
		job.Host,
		string(stdoutJSON),
		string(dependenciesJSON),
		int(job.State),
		job.CreatedAt,
		job.ClaimedAt,
		job.CompletedAt,
		job.ErroredAt,
		position,
		string(outputFilesJSON),
		string(sourceFilesJSON),
		job.WorkflowID,
		job.ProgressDone,
		job.ProgressTotal,
		string(resourcesJSON),
		job.InterruptCount,
		job.StartedAt,
		graphJSON,
	)
	if err == nil {
		q.noteSavedLocked(job.ID)
	}

	return err
}

// loadJobsFromDB loads all jobs from the database
func (q *Queue) loadJobsFromDB() error {
	if q.Db == nil {
		return nil // No database connection
	}

	query := `
	SELECT id, command, arguments, input, COALESCE(original_input, ''), COALESCE(host, ''), stdout, dependencies, state,
		   created_at, claimed_at, completed_at, errored_at, job_order_position,
		   COALESCE(output_files, '[]'), COALESCE(source_files, '[]'), COALESCE(workflow_id, ''),
		   COALESCE(progress_done, 0), COALESCE(progress_total, 0), COALESCE(resources, ''),
		   COALESCE(interrupt_count, 0), started_at, COALESCE(graph, '')
	FROM jobs
	ORDER BY job_order_position`

	rows, err := q.Db.Query(query)
	if err != nil {
		return err
	}
	defer rows.Close()

	var resumedJobs []string
	var interruptedIDs []string

	for rows.Next() {
		var job Job
		var argumentsJSON, stdoutJSON, dependenciesJSON, outputFilesJSON, sourceFilesJSON, resourcesJSON, graphJSON string
		var state int
		var position int
		var startedAt sql.NullTime

		err := rows.Scan(
			&job.ID,
			&job.Command,
			&argumentsJSON,
			&job.Input,
			&job.OriginalInput,
			&job.Host,
			&stdoutJSON,
			&dependenciesJSON,
			&state,
			&job.CreatedAt,
			&job.ClaimedAt,
			&job.CompletedAt,
			&job.ErroredAt,
			&position,
			&outputFilesJSON,
			&sourceFilesJSON,
			&job.WorkflowID,
			&job.ProgressDone,
			&job.ProgressTotal,
			&resourcesJSON,
			&job.InterruptCount,
			&startedAt,
			&graphJSON,
		)
		if err != nil {
			log.Printf("Error scanning job row: %v", err)
			continue
		}

		// Deserialize JSON arrays
		if err := json.Unmarshal([]byte(argumentsJSON), &job.Arguments); err != nil {
			job.Arguments = []string{}
		}
		if err := json.Unmarshal([]byte(stdoutJSON), &job.Stdout); err != nil {
			job.Stdout = []string{}
		}
		if err := json.Unmarshal([]byte(dependenciesJSON), &job.Dependencies); err != nil {
			job.Dependencies = []string{}
		}
		if err := json.Unmarshal([]byte(outputFilesJSON), &job.OutputFiles); err != nil {
			job.OutputFiles = []string{}
		}
		if err := json.Unmarshal([]byte(sourceFilesJSON), &job.SourceFiles); err != nil {
			job.SourceFiles = []string{}
		}
		if err := json.Unmarshal([]byte(resourcesJSON), &job.Resources); err != nil {
			job.Resources = nil
		}
		if graphJSON != "" {
			var g jobGraph
			if err := json.Unmarshal([]byte(graphJSON), &g); err == nil {
				job.Bindings, job.Final, job.OutputValues = g.Bindings, g.Final, g.Values
			}
		}

		job.State = JobState(state)

		// Run timestamps. Rows from before started_at existed: the last
		// claim is the best start we have. Rows from before CompletedAt was
		// stamped on every terminal state: an error's ErroredAt is its end.
		if startedAt.Valid {
			job.StartedAt = startedAt.Time
		}
		if job.StartedAt.IsZero() && !job.ClaimedAt.IsZero() && job.State != StatePending {
			job.StartedAt = job.ClaimedAt
		}
		if job.CompletedAt.IsZero() && job.State == StateError && !job.ErroredAt.IsZero() {
			job.CompletedAt = job.ErroredAt
		}

		if job.Host == "" {
			job.Host = getHost(job.Command, job.Input)
		}
		// Legacy rows (or rows written before a resolver was registered) have
		// no resources; re-resolve so old queued jobs still respect the
		// machine-wide caps after an upgrade.
		if len(job.Resources) == 0 {
			job.Resources = getResources(job.Command, job.Arguments, job.Input)
		}

		// A job still in-progress at startup means its runner died without
		// finishing (crash, OOM, unclean shutdown). Resume it a bounded
		// number of times, then fail it — otherwise a job that kills the
		// server (e.g. OOM) resumes on every boot and crashloops forever.
		if job.State == StateInProgress {
			job.ClaimedAt = time.Time{}
			if job.InterruptCount >= maxJobResumes {
				job.State = StateError
				job.ErroredAt = time.Now()
				job.markEnded(job.ErroredAt)
				job.Stdout = append(job.Stdout, fmt.Sprintf(
					"Not auto-resumed: interrupted %d times without completing "+
						"(possible out-of-memory). Restart it manually if intended.",
					job.InterruptCount))
			} else {
				job.InterruptCount++
				job.State = StatePending
				resumedJobs = append(resumedJobs, job.ID)
			}
			interruptedIDs = append(interruptedIDs, job.ID)
		}

		// Recreate context and cancel function
		ctx, cancel := context.WithCancel(context.Background())
		job.Ctx = ctx
		job.Cancel = cancel

		q.Jobs[job.ID] = &job
		q.JobOrder = append(q.JobOrder, job.ID)
		// Rebuild the path→job index for jobs that are still active. Query
		// jobs re-enter the index when they re-resolve at claim time.
		q.indexJobFromDefinitionLocked(&job)
	}

	// Persist the interrupt decisions now that the SELECT cursor is closed
	// (writing mid-iteration deadlocks on SQLITE_BUSY). Doing it before the
	// resumed jobs are signaled means the incremented count / failed state
	// is durable even if a resumed job OOMs the pod again immediately.
	for _, id := range interruptedIDs {
		if j, ok := q.Jobs[id]; ok {
			if err := q.saveJobToDB(j); err != nil {
				log.Printf("failed to persist interrupt decision for job %s: %v", id, err)
			}
		}
	}

	if len(resumedJobs) > 0 {
		log.Printf("Resumed %d jobs that were in progress: %v", len(resumedJobs), resumedJobs)
		// Signal that jobs are available
		for _, jobID := range resumedJobs {
			select {
			case q.Signal <- jobID:
			default:
				// Channel full, skip
			}
		}
	}

	return rows.Err()
}

// removeJobFromDB removes a job from the database
func (q *Queue) removeJobFromDB(jobID string) error {
	if q.Db == nil {
		return nil // No database connection
	}

	_, err := q.Db.Exec("DELETE FROM jobs WHERE id = ?", jobID)
	return err
}

// SaveAllJobsToDB saves all current jobs to the database
func (q *Queue) SaveAllJobsToDB() error {
	if q.Db == nil {
		return nil // No database connection
	}

	q.mu.Lock()
	defer q.mu.Unlock()

	for _, job := range q.Jobs {
		if err := q.saveJobToDB(job); err != nil {
			log.Printf("Failed to save job %s to database: %v", job.ID, err)
		}
	}

	return nil
}

// AddJob adds a new job to the queue with the given dependencies.
// It generates a UUID for the job if not provided and returns it.
func (q *Queue) AddJob(id string, command string, arguments []string, input string, dependencies []string) (string, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if id == "" {
		id = uuid.NewString()
	}
	if _, exists := q.Jobs[id]; exists {
		// Extremely unlikely to happen due to UUID uniqueness,
		// but we check for completeness.
		return "", errors.New("job with given ID already exists")
	}

	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{
		ID:            id,
		Input:         input,
		OriginalInput: input,
		Command:       command,
		Arguments:     arguments,
		Dependencies:  dependencies,
		State:         StatePending,
		Ctx:           ctx,
		Cancel:        cancel,
		CreatedAt:     time.Now(),
		Host:          getHost(command, input),
		Resources:     getResources(command, arguments, input),
	}
	q.Jobs[id] = job
	q.JobOrder = append(q.JobOrder, id)
	q.indexJobFromDefinitionLocked(job)

	// Save to database
	if err := q.saveJobToDB(job); err != nil {
		log.Printf("Failed to save job to database: %v", err)
	}

	// Broadcast the new job to the Signal channel
	q.signalLocked(id)
	error := serializeListUpdate("create", job)
	if error != nil {
		return "", error
	}

	return id, nil
}

// Adds each job from the workflow.
// Does not acquire lock, so must be called from a function that does.
func (q *Queue) AddWorkflow(w Workflow) ([]string, error) {
	var jobIDs []string

	workflowID := w.WorkflowID
	if workflowID == "" {
		workflowID = uuid.NewString()
	}

	for _, task := range w.Tasks {
		// Ensure dependencies exist (basic check, could be improved)
		// Since we process a list, we assume the client sends a valid DAG or at least valid IDs.
		// If IDs are not provided by client, they should be generated there or here.
		// However, for DAG dependencies to work, IDs must be known.
		// So we assume the client provides IDs for tasks that are dependencies.
		// Or we could generate them here if not provided, but linking them up requires knowing which is which.
		// Let's assume the Workflow struct comes with pre-linked IDs if there are deps.
		// If ID is empty, AddJob will generate one, but then nothing can depend on it unless we return it.

		id, err := q.AddJob(task.ID, task.Command, task.Arguments, task.Input, task.Dependencies)
		if err != nil {
			return jobIDs, err
		}
		// Set WorkflowID on the newly created job
		q.mu.Lock()
		if job, ok := q.Jobs[id]; ok {
			job.WorkflowID = workflowID
			job.Bindings = task.Bindings
			job.Final = task.Final
			if err := q.saveJobToDB(job); err != nil {
				log.Printf("Failed to save workflow ID to database: %v", err)
			}
		}
		q.mu.Unlock()
		jobIDs = append(jobIDs, id)
	}
	return jobIDs, nil
}

func (q *Queue) CopyJob(id string) (string, error) {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return "", errors.New("job not found")
	}

	newID := uuid.NewString()
	if _, exists := q.Jobs[newID]; exists {
		return "", errors.New("job with given ID already exists")
	}
	ctx, cancel := context.WithCancel(context.Background())

	newJob := *job
	newJob.ID = newID
	newJob.Stdout = []string{}
	newJob.OutputFiles = []string{}
	newJob.SourceFiles = []string{}
	newJob.OutputValues = nil
	newJob.State = StatePending
	newJob.ProgressDone = 0
	newJob.ProgressTotal = 0
	newJob.CreatedAt = time.Now()
	newJob.StartedAt = time.Time{}
	newJob.ClaimedAt = time.Time{}
	newJob.CompletedAt = time.Time{}
	newJob.ErroredAt = time.Time{}
	newJob.Cancel = cancel
	newJob.Ctx = ctx
	newJob.OriginalInput = job.OriginalInput
	// Host is copied from original job

	q.Jobs[newID] = &newJob
	q.JobOrder = append(q.JobOrder, newID)
	q.indexJobFromDefinitionLocked(&newJob)

	// Save to database
	if err := q.saveJobToDB(&newJob); err != nil {
		log.Printf("Failed to save copied job to database: %v", err)
	}

	// Broadcast the new job to the Signal channel
	q.signalLocked(newID)
	error := serializeListUpdate("create", &newJob)
	if error != nil {
		return "", error
	}

	return newID, nil
}

// ClaimJob tries to find a pending job whose dependencies are all completed,
// in FIFO order. If successful, it returns the job and marks it as InProgress.
// If no suitable job is found, it returns nil and no error.
func (q *Queue) ClaimJob() (*Job, error) {
	q.mu.Lock()
	defer q.mu.Unlock()

	for q.firstPending < len(q.JobOrder) &&
		q.Jobs[q.JobOrder[q.firstPending]].State != StatePending {
		q.firstPending++
	}
	for _, jobID := range q.JobOrder[q.firstPending:] {
		job := q.Jobs[jobID]
		if job.State == StatePending && q.canClaim(job) {
			// Resources follow the machine's setup at the moment the job
			// starts (they may depend on where its engine runs now): set at
			// AddJob, or at load before the engine routes were applied, they
			// can be stale, e.g. a reshoot made while reshoot ran here kept
			// local-compute after reshoot moved to a pool and blocked the
			// pool's second job. Fixed from here until the job leaves
			// InProgress, so inc/dec of its buckets always match.
			if resourceResolver != nil {
				job.Resources = getResources(job.Command, job.Arguments, job.OriginalInput)
			}
			// Every bucket the job occupies (host + resources) must have a
			// free slot — resource-heavy jobs hold all the buckets their work
			// actually uses.
			if !q.hasCapacityLocked(job) {
				continue
			}
			// Last, as it may reserve: the job's engine has a place to run
			if claimGate != nil && !claimGate(job) {
				continue
			}

			job.State = StateInProgress
			job.markStarted(time.Now())
			q.incRunningLocked(job)

			if len(job.Bindings) > 0 || job.Final != "" {
				// A graph job: each input and bound option gets exactly the
				// sources wired to it.
				q.resolveBindingsLocked(job)
			} else {
				// Construct effective input from OriginalInput and parent outputs
				var inputBuilder strings.Builder
				inputBuilder.WriteString(job.OriginalInput)
				for _, depID := range job.Dependencies {
					if depJob, ok := q.Jobs[depID]; ok {
						// Prefer OutputFiles; fall back to Stdout for legacy tasks
						source := depJob.OutputFiles
						if len(source) == 0 {
							source = depJob.Stdout
						}
						for _, line := range source {
							if inputBuilder.Len() > 0 {
								inputBuilder.WriteString("\n")
							}
							inputBuilder.WriteString(line)
						}
					}
				}
				job.Input = inputBuilder.String()
			}

			// Save to database
			if err := q.saveJobToDB(job); err != nil {
				log.Printf("Failed to save job state to database: %v", err)
			}

			err := serializeListUpdate("update", job)
			if err != nil {
				return nil, err
			}
			return job, nil
		}
	}

	// No claimable job found
	return nil, nil
}

// canClaim checks if a job's dependencies are all completed.
func (q *Queue) canClaim(job *Job) bool {
	for _, dep := range job.Dependencies {
		depJob, exists := q.Jobs[dep]
		if !exists {
			// If dependency doesn't exist, can't claim
			return false
		}
		if depJob.State != StateCompleted {
			// If any dependency is not completed, can't claim
			return false
		}
	}
	return true
}

// ErrorJob sets a job's state to error if it is currently in progress.
func (q *Queue) ErrorJob(id string) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	if job.State != StateInProgress {
		return errors.New("job is not in progress, cannot set error")
	}
	if job.preemptPause {
		// The "error" is the run dying from a preemptive pause's cancelled
		// context (tasks report their own failures): park it instead.
		return q.pauseJobLocked(job)
	}

	job.State = StateError
	job.ErroredAt = time.Now()
	job.markEnded(job.ErroredAt)
	q.decRunningLocked(job)
	delete(q.pauseRequests, id)
	job.PauseRequested = false
	q.dropJobItemsLocked(id)

	// Save to database
	if err := q.saveJobToDB(job); err != nil {
		log.Printf("Failed to save job error state to database: %v", err)
	}

	// A broadcast failure must not skip cancelling dependents, or they sit
	// pending forever behind a job that will never succeed.
	if err := serializeListUpdate("update", job); err != nil {
		log.Printf("Failed to broadcast job error state: %v", err)
	}

	// Cancel pending dependents in the same workflow
	if job.WorkflowID != "" {
		q.cancelWorkflowDependentsLocked(id, job.WorkflowID)
	}
	q.workflowSettledLocked(job)

	return nil
}

// cancelWorkflowDependentsLocked cancels all pending jobs in the workflow
// that transitively depend on the errored job. Must be called with mu held.
func (q *Queue) cancelWorkflowDependentsLocked(erroredID, workflowID string) {
	cancelled := map[string]bool{erroredID: true}
	changed := true
	for changed {
		changed = false
		for _, j := range q.Jobs {
			if j.WorkflowID != workflowID || j.State != StatePending {
				continue
			}
			if cancelled[j.ID] {
				continue
			}
			for _, dep := range j.Dependencies {
				if cancelled[dep] {
					j.State = StateCancelled
					j.markEnded(time.Now())
					j.Cancel()
					cancelled[j.ID] = true
					q.dropJobItemsLocked(j.ID)
					changed = true
					if err := q.saveJobToDB(j); err != nil {
						log.Printf("Failed to save cancelled job %s: %v", j.ID, err)
					}
					_ = serializeListUpdate("update", j)
					break
				}
			}
		}
	}
}

// CancelJob sets a job's state to cancelled if it is currently pending,
// in progress, or paused.
func (q *Queue) CancelJob(id string) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	if job.State != StatePending && job.State != StateInProgress && job.State != StatePaused {
		return errors.New("job is not pending, in progress, or paused, cannot cancel")
	}
	if job.State == StateInProgress && job.preemptPause {
		// A task noticing its preempt-paused context reports "cancelled";
		// park it. (A user cancel clears the preempt first: UserCancelJob.)
		return q.pauseJobLocked(job)
	}
	job.Cancel()

	if job.State == StateInProgress {
		// Keep the buckets until the task has really stopped: a cancelled
		// diffusion/ffmpeg run can take seconds to wind down, and freeing
		// its GPU slot now let the next ~20 GB job start on top of it.
		job.cancelHold = true
	}

	job.State = StateCancelled
	job.markEnded(time.Now())
	delete(q.pauseRequests, id)
	job.PauseRequested = false
	job.preemptPause = false
	q.dropJobItemsLocked(id)

	// Save to database
	if err := q.saveJobToDB(job); err != nil {
		log.Printf("Failed to save job cancellation to database: %v", err)
	}
	q.workflowSettledLocked(job)

	err := serializeListUpdate("update", job)
	if err != nil {
		return err
	}

	return nil
}

// ReleaseCancelled frees the buckets of a job cancelled mid-run, once its
// task has returned. The runner calls it after every task; it is a no-op
// for any job that is not holding buckets past its cancellation.
func (q *Queue) ReleaseCancelled(id string) {
	q.mu.Lock()
	job, ok := q.Jobs[id]
	if !ok || !job.cancelHold {
		q.mu.Unlock()
		return
	}
	job.cancelHold = false
	q.decRunningLocked(job)
	q.mu.Unlock()
}

// RequestPause asks a running or pending job to pause. A pending job pauses
// immediately (it just stops being claimable). An in-progress job either
// pauses GRACEFULLY — it keeps running until its task polls PauseRequested at
// the next item boundary and returns ErrPaused, so the current item's writes
// always complete first — or, with preempt, is stopped NOW: its context is
// cancelled and the runner parks it as Paused once the task returns (the
// interrupted item restarts on resume). Preempt is for tasks whose single
// "item" is a long GPU run (reshoot, retouch…) that has no pause point.
func (q *Queue) RequestPause(id string, preempt bool) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	switch job.State {
	case StatePending:
		return q.pauseJobLocked(job)
	case StateInProgress:
		if q.pauseRequests == nil {
			q.pauseRequests = make(map[string]struct{})
		}
		q.pauseRequests[id] = struct{}{}
		job.PauseRequested = true
		if preempt && !job.preemptPause {
			job.preemptPause = true
			if job.Cancel != nil {
				job.Cancel()
			}
		}
		return serializeListUpdate("update", job)
	default:
		return errors.New("job is not pending or in progress, cannot pause")
	}
}

// UserCancelJob is CancelJob for an explicit user/API cancel: it overrides a
// pending preemptive pause so the job really ends Cancelled.
func (q *Queue) UserCancelJob(id string) error {
	q.mu.Lock()
	if job, ok := q.Jobs[id]; ok {
		job.preemptPause = false
	}
	q.mu.Unlock()
	return q.CancelJob(id)
}

// PausePreempted reports whether the job's run was stopped by a preemptive
// pause (so a cancelled context means "park", not "cancel").
func (q *Queue) PausePreempted(id string) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	job, ok := q.Jobs[id]
	return ok && job.preemptPause
}

// PauseRequested reports whether a pause has been requested for the job.
// Task item loops poll this between items.
func (q *Queue) PauseRequested(id string) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	_, ok := q.pauseRequests[id]
	return ok
}

// PauseJob transitions an in-progress (or pending) job to Paused. Called by
// the runner when a task returns ErrPaused. Progress and all per-item writes
// are preserved; ResumeJob re-queues the job.
func (q *Queue) PauseJob(id string) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}
	if job.State != StateInProgress && job.State != StatePending {
		return errors.New("job is not in progress or pending, cannot pause")
	}
	return q.pauseJobLocked(job)
}

// pauseJobLocked performs the Paused transition. Must be called with mu held.
func (q *Queue) pauseJobLocked(job *Job) error {
	if job.State == StateInProgress {
		q.decRunningLocked(job)
	}
	job.State = StatePaused
	delete(q.pauseRequests, job.ID)
	job.PauseRequested = false
	if job.preemptPause || (job.Ctx != nil && job.Ctx.Err() != nil) {
		// The preempted run's context is spent; the resume needs a live one.
		// Safe: the task has already returned when the runner parks the job.
		job.Ctx, job.Cancel = context.WithCancel(context.Background())
	}
	job.preemptPause = false

	if err := q.saveJobToDB(job); err != nil {
		log.Printf("Failed to save job pause to database: %v", err)
	}
	return serializeListUpdate("update", job)
}

// ResumeJob re-queues a paused job. The task re-resolves its input when
// re-claimed; already-processed items are skipped via each task's
// skip-existing checks (and best-effort progress offsets for overwrite runs).
func (q *Queue) ResumeJob(id string) error {
	q.mu.Lock()

	job, exists := q.Jobs[id]
	if !exists {
		q.mu.Unlock()
		return errors.New("job not found")
	}
	if job.State != StatePaused {
		q.mu.Unlock()
		return errors.New("job is not paused, cannot resume")
	}

	job.State = StatePending
	q.firstPending = 0 // a job mid-history is claimable again
	job.ClaimedAt = time.Time{}
	delete(q.pauseRequests, id)
	job.PauseRequested = false

	if err := q.saveJobToDB(job); err != nil {
		log.Printf("Failed to save job resume to database: %v", err)
	}
	err := serializeListUpdate("update", job)
	q.mu.Unlock()

	// Signal outside the lock: ClaimJob (triggered by the runner) takes mu.
	select {
	case q.Signal <- id:
	default:
	}
	return err
}

// progressBroadcastInterval throttles per-item progress SSE broadcasts and DB
// persists — a fast op (hashing) can finish thousands of items per second and
// must not turn each into a broadcast plus a row rewrite. First and final
// updates always go out.
const progressBroadcastInterval = 250 * time.Millisecond

// SerializedProgress is the payload of the "progress" SSE event.
type SerializedProgress struct {
	UpdateType string `json:"updateType"` // always "progress"
	ID         string `json:"id"`
	Done       int    `json:"done"`
	Total      int    `json:"total"`
}

// SetJobProgress records item-level progress for a job and broadcasts it as a
// "progress" SSE event (throttled). Tasks call it once when the input/query
// resolves (done=0, total=N) and again as each item finishes.
func (q *Queue) SetJobProgress(id string, done, total int) error {
	q.mu.Lock()

	job, exists := q.Jobs[id]
	if !exists {
		q.mu.Unlock()
		return errors.New("job not found")
	}

	job.ProgressDone = done
	job.ProgressTotal = total

	now := time.Now()
	final := total > 0 && done >= total
	broadcast := final || done == 0 || now.Sub(job.lastProgressBroadcast) >= progressBroadcastInterval
	persist := final || done == 0 || now.Sub(job.lastProgressPersist) >= progressBroadcastInterval
	if broadcast {
		job.lastProgressBroadcast = now
	}
	if persist {
		job.lastProgressPersist = now
		// Targeted UPDATE: a full saveJobToDB rewrites the whole row (including
		// the stdout JSON blob) which is far too heavy per item.
		if q.Db != nil {
			if _, err := q.Db.Exec(`UPDATE jobs SET progress_done = ?, progress_total = ? WHERE id = ?`, done, total, id); err != nil {
				log.Printf("Failed to persist job progress: %v", err)
			}
		}
	}
	q.mu.Unlock()

	if !broadcast {
		return nil
	}
	payload, err := json.Marshal(SerializedProgress{
		UpdateType: "progress",
		ID:         id,
		Done:       done,
		Total:      total,
	})
	if err != nil {
		return err
	}
	stream.Broadcast(stream.Message{Type: "progress", Msg: string(payload)})
	return nil
}

// UpdateJobStdout updates the job's stdout with the given string.
func (q *Queue) PushJobStdout(id string, stdout string) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	job.Stdout = append(job.Stdout, stdout)

	// Persisted by the flusher, not per line (see persist.go).
	q.markDirtyLocked(id)

	err := serializeStdout(stdout, id)
	if err != nil {
		return nil
	}
	return nil
}

// RegisterOutputFile appends a file path to the job's OutputFiles list.
// These paths are used by ClaimJob to construct input for downstream jobs,
// keeping file paths separate from diagnostic stdout.
// RegisterOutputFile appends a file path to the job's OutputFiles list.
// An optional source argument records which original input file produced
// this output (kept in parallel in SourceFiles). Pass the source when the
// output was derived from a specific input so downstream tasks like "save"
// can recover the original filename.
func (q *Queue) RegisterOutputFile(id string, path string, source ...string) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	job.OutputFiles = append(job.OutputFiles, path)
	src := ""
	if len(source) > 0 {
		src = source[0]
	}
	job.SourceFiles = append(job.SourceFiles, src)

	// Persisted by the flusher, not per output (see persist.go).
	q.markDirtyLocked(id)

	return nil
}

// RegisterOutputFiles appends many output paths in a SINGLE job save.
//
// Use it whenever the count scales with the job's item count. Calling
// RegisterOutputFile in a loop is quadratic: every call re-serializes the
// whole (growing) OutputFiles array and rewrites the entire job row, so a
// 100k-item job spends far longer persisting its output list than doing the
// work it lists — and it does so on the shared SQLite connection, stalling the
// rest of the server. Sources are recorded as empty (no per-output origin).
func (q *Queue) RegisterOutputFiles(id string, paths []string) error {
	if len(paths) == 0 {
		return nil
	}

	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	job.OutputFiles = append(job.OutputFiles, paths...)
	job.SourceFiles = append(job.SourceFiles, make([]string, len(paths))...)

	q.markDirtyLocked(id)

	return nil
}

// signalLocked wakes the runner for id without ever blocking while q.mu is
// held. The runner's consumer takes q.mu (ClaimJob) after receiving, so a
// blocking send on a full channel under the lock deadlocks the whole queue;
// when the buffer is full the send is handed to a goroutine instead.
func (q *Queue) signalLocked(id string) {
	select {
	case q.Signal <- id:
	default:
		go func() { q.Signal <- id }()
	}
}

// CompleteJob marks the specified job as completed if it is currently InProgress.
// Returns an error if the job does not exist, or if it's not in a valid state to be completed.
func (q *Queue) CompleteJob(id string) error {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	if job.State != StateInProgress {
		return errors.New("job is not in progress, cannot complete")
	}

	job.State = StateCompleted
	job.markEnded(time.Now())
	q.decRunningLocked(job)
	delete(q.pauseRequests, id)
	job.PauseRequested = false
	q.dropJobItemsLocked(id)

	// Save to database
	if err := q.saveJobToDB(job); err != nil {
		log.Printf("Failed to save job completion to database: %v", err)
	}
	q.workflowSettledLocked(job)

	err := serializeListUpdate("update", job)
	if err != nil {
		return nil
	}
	return nil
}

// ActiveJobsForCommand avoids copying the entire job history on each
// refresh of a picker that only needs outstanding jobs for one task.
func (q *Queue) ActiveJobsForCommand(command string) []Job {
	q.mu.Lock()
	defer q.mu.Unlock()
	var jobs []Job
	for _, job := range q.Jobs {
		if job.Command == command && !job.State.IsTerminal() {
			snap := *job
			snap.Arguments = append([]string(nil), job.Arguments...)
			jobs = append(jobs, snap)
		}
	}
	return jobs
}

// GetJobs returns a slice of all jobs in the queue sorted by CreatedAt time in descending order.

func (q *Queue) GetJobs() []Job {
	q.mu.Lock()
	defer q.mu.Unlock()
	jobs := make([]Job, 0, len(q.JobOrder))
	for i := len(q.JobOrder) - 1; i >= 0; i-- {
		if job, ok := q.Jobs[q.JobOrder[i]]; ok {
			jobs = append(jobs, *job)
		}
	}
	return jobs
}

// JobSnapshot copies one job under the queue lock, with up to `tail` of its
// most recent stdout lines (which the Job's JSON omits). For pollers such as
// GET /api/job/{id}; GetJob's pointer must not be read without the lock.
func (q *Queue) JobSnapshot(id string, tail int) (Job, []string, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	job, exists := q.Jobs[id]
	if !exists {
		return Job{}, nil, false
	}
	snap := *job
	snap.OutputFiles = append([]string(nil), job.OutputFiles...)
	if job.OutputValues != nil {
		snap.OutputValues = make(map[string]string, len(job.OutputValues))
		for k, v := range job.OutputValues {
			snap.OutputValues[k] = v
		}
	}
	lines := job.Stdout
	if tail >= 0 && len(lines) > tail {
		lines = lines[len(lines)-tail:]
	}
	return snap, append([]string(nil), lines...), true
}

func (q *Queue) GetJob(id string) *Job {
	q.mu.Lock()
	defer q.mu.Unlock()
	job, exists := q.Jobs[id]
	if !exists {
		return nil
	}
	return job
}

// HasDependents reports whether any other job in the same workflow lists id
// as a dependency, i.e. whether a later step will consume this job's output.
// A job with no dependents is the end of its chain (a standalone run included).
func (q *Queue) HasDependents(id string) bool {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, ok := q.Jobs[id]
	if !ok {
		return false
	}
	for _, other := range q.Jobs {
		if other.ID == id || other.WorkflowID != job.WorkflowID || job.WorkflowID == "" {
			continue
		}
		for _, dep := range other.Dependencies {
			if dep == id {
				return true
			}
		}
	}
	return false
}

// GetWorkflowOutputFiles returns all OutputFiles paths for jobs matching the given workflowID.
func (q *Queue) GetWorkflowOutputFiles(workflowID string) []string {
	q.mu.Lock()
	defer q.mu.Unlock()

	var paths []string
	for _, job := range q.Jobs {
		if job.WorkflowID == workflowID {
			paths = append(paths, job.OutputFiles...)
		}
	}
	return paths
}

// GetSourceMap returns a map from output path to the ultimate original
// source path, resolved through the entire workflow chain. For each
// output of the given job's parents, it follows SourceFiles pointers
// back through ancestor jobs until it reaches a source that isn't itself
// an output of any job in the workflow.
func (q *Queue) GetSourceMap(jobID string) map[string]string {
	q.mu.Lock()
	defer q.mu.Unlock()

	job, ok := q.Jobs[jobID]
	if !ok {
		return nil
	}

	// Build a global output->source index across all workflow jobs.
	outputToSource := make(map[string]string)
	for _, j := range q.Jobs {
		if j.WorkflowID != job.WorkflowID || job.WorkflowID == "" {
			continue
		}
		for i, out := range j.OutputFiles {
			if i < len(j.SourceFiles) && j.SourceFiles[i] != "" {
				outputToSource[out] = j.SourceFiles[i]
			}
		}
	}

	// For each output of the direct parents, resolve to the original source.
	m := make(map[string]string)
	for _, depID := range job.Dependencies {
		dep, ok := q.Jobs[depID]
		if !ok {
			continue
		}
		for i, out := range dep.OutputFiles {
			src := out
			if i < len(dep.SourceFiles) && dep.SourceFiles[i] != "" {
				src = dep.SourceFiles[i]
			}
			// Walk back through the chain to the original.
			for depth := 0; depth < 100; depth++ {
				prev, ok := outputToSource[src]
				if !ok || prev == src {
					break
				}
				src = prev
			}
			m[out] = src
		}
	}
	return m
}

func (q *Queue) RemoveJob(id string) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	job, exists := q.Jobs[id]
	if !exists {
		return errors.New("job not found")
	}

	if job.State == StateInProgress || job.cancelHold {
		q.decRunningLocked(job)
	}

	delete(q.pauseRequests, id)
	job.PauseRequested = false
	q.dropJobItemsLocked(id)
	delete(q.Jobs, id)
	delete(q.dirty, id)
	delete(q.lastSaved, id)
	for i, jobId := range q.JobOrder {
		if jobId == id {
			q.JobOrder = append(q.JobOrder[:i], q.JobOrder[i+1:]...)
			break
		}
	}
	q.firstPending = 0 // indices shifted

	// Remove from database
	if err := q.removeJobFromDB(id); err != nil {
		log.Printf("Failed to remove job from database: %v", err)
	}

	err := serializeListUpdate("delete", &Job{ID: id})
	if err != nil {
		return err
	}
	return nil
}

// ClearFinishedJobs removes every job that has reached a terminal state:
// Completed, Cancelled, and Error. Jobs that still represent work the user
// expects to happen are kept — running (InProgress), waiting to run
// (Pending), and Paused — so clearing the history can never silently drop a
// queued or suspended job.
// Returns the number of jobs cleared and any error that occurred.
func (q *Queue) ClearFinishedJobs() (int, error) {
	q.mu.Lock()
	defer q.mu.Unlock()

	// One pass to split the order, one transaction for the deletes: removing
	// each job with its own JobOrder scan and autocommit DELETE was O(n^2)
	// and held q.mu for minutes on a large history.
	var jobsToRemove []string
	kept := q.JobOrder[:0:0]
	for _, jobID := range q.JobOrder {
		switch q.Jobs[jobID].State {
		case StateCompleted, StateCancelled, StateError:
			jobsToRemove = append(jobsToRemove, jobID)
		default:
			kept = append(kept, jobID)
		}
	}
	if len(jobsToRemove) == 0 {
		return 0, nil
	}
	q.JobOrder = kept
	q.firstPending = 0 // indices shifted

	if q.Db != nil {
		if err := q.deleteJobsFromDB(jobsToRemove); err != nil {
			log.Printf("Failed to remove finished jobs from database: %v", err)
		}
	}

	for _, jobID := range jobsToRemove {
		if q.Jobs[jobID].cancelHold {
			q.decRunningLocked(q.Jobs[jobID])
		}
		q.dropJobItemsLocked(jobID)
		delete(q.Jobs, jobID)
		delete(q.dirty, jobID)
		delete(q.lastSaved, jobID)
	}
	for i, jobID := range jobsToRemove {
		// Broadcast the delete event
		if err := serializeListUpdate("delete", &Job{ID: jobID}); err != nil {
			return i, err
		}
	}

	return len(jobsToRemove), nil
}

// deleteJobsFromDB deletes many job rows in a single transaction.
func (q *Queue) deleteJobsFromDB(ids []string) error {
	tx, err := q.Db.Begin()
	if err != nil {
		return err
	}
	st, err := tx.Prepare("DELETE FROM jobs WHERE id = ?")
	if err != nil {
		_ = tx.Rollback()
		return err
	}
	defer st.Close()
	for _, id := range ids {
		if _, err := st.Exec(id); err != nil {
			_ = tx.Rollback()
			return err
		}
	}
	return tx.Commit()
}

type SerializedJob struct {
	UpdateType string `json:"updateType"`
	Job        Job    `json:"job"`
	HTML       string `json:"html"`
}

type SerializedStdout struct {
	UpdateType string `json:"updateType"`
	Line       string `json:"line"`
}

// serializeListUpdate serializes the given job and broadcasts it with the specified update type.
// It returns an error if template execution or JSON marshalling fails.
func serializeListUpdate(updateType string, job *Job) error {
	var html bytes.Buffer
	if err := renderer.Templates().ExecuteTemplate(&html, "jobRow", job); err != nil {
		return fmt.Errorf("error executing template: %v", err)
	}

	serializedEvent := SerializedJob{
		UpdateType: updateType,
		Job:        *job,
		HTML:       html.String(),
	}
	j, err := json.Marshal(serializedEvent)
	if err != nil {
		return fmt.Errorf("error marshalling event: %v", err)
	}

	stream.Broadcast(stream.Message{Type: updateType, Msg: string(j)})
	return nil
}

func serializeStdout(line string, id string) error {
	serializedEvent := SerializedStdout{
		UpdateType: "stdout",
		Line:       line,
	}

	j, err := json.Marshal(serializedEvent)
	if err != nil {
		return fmt.Errorf("error marshalling event: %v", err)
	}
	//Type should be in the format `stdout-<job-id>`
	stream.Broadcast(stream.Message{Type: "stdout-" + id, Msg: string(j)})
	return nil
}

// Helper methods

// HostResolverFunc maps a job's (command, input) pair to a concurrency
// bucket name. The bucket is then governed by HostLimits / RunningCounts;
// see ClaimJob. Inject one with SetHostResolver to keep task-specific
// policy out of jobqueue. The default resolver preserves the previous
// inline behavior so packages that don't override get the same result.
type HostResolverFunc func(command, input string) string

var hostResolver HostResolverFunc = defaultHostResolver

// SetHostResolver replaces the host-bucket resolver. Call once at startup
// (before any AddJob / loadJobsFromDB), typically with the tasks package's
// registry so per-task host policy stays alongside the tasks themselves.
func SetHostResolver(fn HostResolverFunc) {
	if fn == nil {
		hostResolver = defaultHostResolver
		return
	}
	hostResolver = fn
}

// defaultHostResolver mirrors the historical getHost behavior: URL hostname
// for "ingest", "localhost" for everything else. Kept here so existing
// jobqueue tests and any consumer that doesn't register a resolver still
// see the same buckets as before.
func defaultHostResolver(command, input string) string {
	if command == "ingest" {
		u, err := url.Parse(input)
		if err == nil && u.Host != "" {
			return strings.TrimPrefix(u.Hostname(), "www.")
		}
	}
	return "localhost"
}

// getHost is retained as a tiny shim so the existing internal call sites
// don't need to change shape.
func getHost(command, input string) string {
	return hostResolver(command, input)
}

// ResourceResolverFunc maps a job to the ADDITIONAL concurrency buckets it
// occupies besides its Host — one per machine resource the work consumes
// (GPU-bound model pools, the shared local-compute slot, ...). Arguments are
// included because composite jobs (e.g. `process --ops=...`) declare their
// workload there.
type ResourceResolverFunc func(command string, arguments []string, input string) []string

var resourceResolver ResourceResolverFunc

// SetResourceResolver installs the resource resolver. Call once at startup
// (alongside SetHostResolver, before any AddJob / loadJobsFromDB). nil
// disables it — jobs then occupy only their Host bucket, the historical
// behavior.
func SetResourceResolver(fn ResourceResolverFunc) {
	resourceResolver = fn
}

// ClaimGateFunc is asked, under the queue lock, whether a pending job that has
// room in all its buckets may start now; it may reserve what the job will
// run on (the GPU engine dispatcher reserves a target). It must not call
// back into the queue. A refused job stays pending; whatever freed the
// capacity calls Kick so the runners look again.
type ClaimGateFunc func(job *Job) bool

var claimGate ClaimGateFunc

// SetClaimGate installs the claim gate (nil: every job with bucket room starts).
func SetClaimGate(fn ClaimGateFunc) { claimGate = fn }

// RunEndHook hears that a job's run is over (its task returned), so what the
// claim gate reserved for it is let go if the task never used it.
var runEndHook func(id string)

// SetRunEndHook installs the run-end hook.
func SetRunEndHook(fn func(id string)) { runEndHook = fn }

// RunEnded is called by the runner when a job's task has returned.
func (q *Queue) RunEnded(id string) {
	if runEndHook != nil {
		runEndHook(id)
	}
}

// Kick wakes the runners to look for claimable jobs (capacity outside the
// queue's buckets freed up). Never blocks and takes no lock, so it is safe
// from any goroutine, including one inside the claim gate's callers.
func (q *Queue) Kick() {
	select {
	case q.Signal <- "":
	default:
		go func() { q.Signal <- "" }()
	}
}

func getResources(command string, arguments []string, input string) []string {
	if resourceResolver == nil {
		return nil
	}
	return resourceResolver(command, arguments, input)
}

// jobBuckets returns the deduplicated set of concurrency buckets a job
// occupies: its Host plus any resolved Resources.
func jobBuckets(job *Job) []string {
	out := make([]string, 0, 1+len(job.Resources))
	seen := make(map[string]struct{}, 1+len(job.Resources))
	for _, b := range append([]string{job.Host}, job.Resources...) {
		if b == "" {
			continue
		}
		if _, dup := seen[b]; dup {
			continue
		}
		seen[b] = struct{}{}
		out = append(out, b)
	}
	return out
}

// hasCapacityLocked reports whether EVERY bucket the job occupies has a free
// slot. Must be called with mu held.
func (q *Queue) hasCapacityLocked(job *Job) bool {
	for _, b := range jobBuckets(job) {
		if q.RunningCounts[b] >= q.getHostLimitLocked(b) {
			return false
		}
	}
	return true
}

// incRunningLocked / decRunningLocked adjust the running counts for every
// bucket the job occupies. Must be called with mu held, exactly once per
// InProgress transition in each direction — all state transitions go through
// these so multi-bucket jobs can't leak capacity.
func (q *Queue) incRunningLocked(job *Job) {
	for _, b := range jobBuckets(job) {
		q.RunningCounts[b]++
	}
}

func (q *Queue) decRunningLocked(job *Job) {
	for _, b := range jobBuckets(job) {
		q.RunningCounts[b]--
	}
}

func (q *Queue) getHostLimitLocked(host string) int {
	if limit, ok := q.HostLimits[host]; ok {
		return limit
	}
	// Default limit for all hosts (including localhost)
	return 1
}

func (q *Queue) SetHostLimit(host string, limit int) {
	q.mu.Lock()
	defer q.mu.Unlock()
	old := q.getHostLimitLocked(host)
	q.HostLimits[host] = limit
	// A wider bucket can take pending jobs now: wake the runner once per new
	// slot, as a job finishing would (it claims one job per signal). Without
	// this a job held by the old limit waited for some unrelated job event,
	// e.g. a switch to a worker pool sat idle until the local run ended.
	for i := old; i < limit; i++ {
		q.signalLocked("")
	}
}

// HostLimit returns a bucket's concurrency cap (0 when unset).
func (q *Queue) HostLimit(host string) int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.HostLimits[host]
}
