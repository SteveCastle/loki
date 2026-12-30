import { useCallback } from 'react';
import { rememberSearch, useSearchOptions } from '../query/search-preferences';

export function useMeaningMode() {
  const { meaning: meaningMode } = useSearchOptions();
  const setMeaningMode = useCallback((meaning: boolean) => {
    rememberSearch({ meaning });
  }, []);
  return { meaningMode, setMeaningMode };
}
