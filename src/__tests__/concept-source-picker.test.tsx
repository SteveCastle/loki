import { fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import ConceptSourcePicker from '../renderer/components/taxonomy/concept-source-picker';

const mockInvoke = jest.fn();
jest.mock('@xstate/react', () => ({
  useSelector: (_service: unknown, selector: any) =>
    selector({ context: { initSessionId: 'local' } }),
}));
jest.mock('../renderer/state', () => ({
  GlobalStateContext: require('react').createContext({ libraryService: {} }),
}));
jest.mock('../renderer/platform', () => ({
  invoke: (...args: unknown[]) => mockInvoke(...args),
}));

function setup(positive = false) {
  mockInvoke
    .mockReset()
    .mockResolvedValue([
      { label: 'Target', category: 'Actions' },
      { label: 'Outside', category: 'Places' },
      { label: 'Inside', category: 'Actions' },
      { label: 'No group', category: null },
      ...Array.from({ length: 300 }, (_, i) => ({
        label: 'Tag ' + i,
        category: 'Suggested',
      })),
    ]);
  const onChange = jest.fn();
  const parentKey = jest.fn();
  render(
    <QueryClientProvider client={new QueryClient()}>
      <div onKeyDown={parentKey}>
        <ConceptSourcePicker
          label="Target"
          category="Actions"
          positive={positive}
          disabled={false}
          value=""
          onChange={onChange}
        />
      </div>
    </QueryClientProvider>
  );
  return {
    onChange,
    parentKey,
    trigger: screen.getByRole('button', { name: 'Source tag' }),
  };
}

it('opens on demand with all categories, pages results, and searches across the full library', async () => {
  const { trigger, onChange } = setup(true);
  expect(mockInvoke).not.toHaveBeenCalled();
  fireEvent.click(trigger);
  await screen.findByRole('button', { name: 'Outside' });
  expect(mockInvoke).toHaveBeenCalledWith('load-all-tags', []);
  expect(screen.queryByRole('button', { name: 'Target' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Tag 7' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Next tags' }));
  expect(screen.getByRole('button', { name: 'Tag 7' })).toBeTruthy();
  const input = screen.getByLabelText('Search tags');
  fireEvent.change(input, { target: { value: 'tAG 299' } });
  fireEvent.click(screen.getByRole('button', { name: 'Tag 299' }));
  expect(onChange).toHaveBeenCalledWith('Tag 299');
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(document.activeElement).toBe(trigger);
});

it('browses uncategorized tags, handles escape locally and reuses the cache', async () => {
  const { trigger, onChange, parentKey } = setup();
  fireEvent.click(trigger);
  const option = (await screen.findByRole('option', {
    name: 'Uncategorized',
  })) as HTMLOptionElement;
  fireEvent.change(screen.getByLabelText('Source category'), {
    target: { value: option.value },
  });
  expect(screen.getByRole('button', { name: 'No group' })).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'Inside' })).toBeNull();
  fireEvent.keyDown(screen.getByLabelText('Search tags'), { key: 'Escape' });
  expect(parentKey).not.toHaveBeenCalled();
  expect(onChange).not.toHaveBeenCalled();
  expect(document.activeElement).toBe(trigger);
  fireEvent.click(trigger);
  fireEvent.click(screen.getByRole('button', { name: 'Use default source' }));
  expect(onChange).toHaveBeenCalledWith('');
  expect(mockInvoke).toHaveBeenCalledTimes(1);
});
