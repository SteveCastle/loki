import { render, fireEvent, screen } from '@testing-library/react';
import QueryInput from '../renderer/components/query-input/QueryInput';
import { SEARCH_OPTIONS_KEY } from '../renderer/query/search-preferences';
import type { Query } from '../renderer/query/types';

const baseProps = {
  query: { predicates: [] } as Query,
  textValue: '',
  onTextChange: () => {},
  onSubmitText: () => {},
  onRemovePredicate: () => {},
  onToggleExclude: () => {},
  onSetPredicateJoin: () => {},
  onClearAll: () => {},
  onClearText: () => {},
};

describe('QueryInput filtering-mode toggle', () => {
  it('shares the saved meaning toggle and media mode across both search bars', () => {
    const props = {
      ...baseProps,
      onScopeQuery: jest.fn(),
      onSubmitVisual: jest.fn(),
    };
    localStorage.setItem(
      SEARCH_OPTIONS_KEY,
      JSON.stringify({ meaning: true, mode: 'photo' })
    );
    const first = render(<QueryInput {...props} />);
    render(<QueryInput {...props} />);
    const openers = () =>
      screen.queryAllByRole('button', { name: /^Search options,/ });
    expect(openers()).toHaveLength(2);
    fireEvent.click(openers()[0]);
    fireEvent.click(screen.getByRole('button', { name: 'Everything' }));
    expect(
      screen.getAllByRole('button', { name: 'Search options, Everything' })
    ).toHaveLength(2);
    fireEvent.click(first.container.querySelector('.query-input-meaning')!);
    expect(openers()).toHaveLength(0);
    expect(JSON.parse(localStorage.getItem(SEARCH_OPTIONS_KEY)!)).toMatchObject(
      {
        meaning: false,
        mode: 'everything',
      }
    );
    localStorage.removeItem(SEARCH_OPTIONS_KEY);
  });

  it('does not render the toggle when no filteringMode is supplied', () => {
    const utils = render(<QueryInput {...baseProps} />);
    expect(
      utils.container.querySelector('.query-input-filter-mode')
    ).toBeNull();
  });

  it('renders the toggle and cycles the mode when supplied', () => {
    const onCycleFilterMode = jest.fn();
    const utils = render(
      <QueryInput
        {...baseProps}
        filteringMode="AND"
        onCycleFilterMode={onCycleFilterMode}
      />
    );
    const button = utils.container.querySelector(
      '.query-input-filter-mode'
    ) as HTMLButtonElement;
    expect(button).not.toBeNull();
    fireEvent.click(button);
    expect(onCycleFilterMode).toHaveBeenCalledTimes(1);
  });

  it('keeps the submit and clear buttons alongside the toggle (additive)', () => {
    // The old query-syntax help button was removed with the cheat sheet;
    // the toggle must coexist with the remaining input buttons.
    const utils = render(
      <QueryInput
        {...baseProps}
        filteringMode="OR"
        onCycleFilterMode={() => {}}
      />
    );
    expect(utils.container.querySelector('.query-input-submit')).not.toBeNull();
    expect(utils.container.querySelector('.query-input-clear')).not.toBeNull();
    expect(
      utils.container.querySelector('.query-input-filter-mode')
    ).not.toBeNull();
  });
});
