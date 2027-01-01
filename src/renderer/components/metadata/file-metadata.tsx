import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Metadata } from '../../../main/metadata';
import { invoke } from '../../platform';

import './file-metadata.css';
import InfoTable from './info-table';
import Tags from './tags';
import PathTree from './path-tree';
import Skeleton, { SkeletonTheme } from 'react-loading-skeleton';
import { Description } from './description';
import Embeddings from './embeddings';
import PathActions from './path-actions';
import GenerationInfo from './generation-info';
import { useCanWrite } from '../../hooks/useCanWrite';
import { useContext } from 'react';
import { GlobalStateContext } from '../../state';
import { resultTagTime } from '../../tag-assignment';
import { useSelector } from '@xstate/react';

const loadFileMetadata = (path: string) => async (): Promise<Metadata> => {
  let metadata: any;
  metadata = await invoke('load-file-metadata', [
    path,
  ]);

  metadata = metadata || { path, tags: '' };
  return metadata as Metadata;
};

export default function FileMetadata({ item }: { item: any }) {
  const { libraryService } = useContext(GlobalStateContext);
  const queryClient = useQueryClient();
  const canWrite = useCanWrite();
  const authToken = useSelector(libraryService, (s) => s.context.authToken);
  const path = item?.path;
  const { data, error, isLoading } = useQuery<Metadata, Error>(
    ['file-metadata', path],
    loadFileMetadata(path),
    { retry: true }
  );

  if (isLoading || !data)
    return (
      <div className="FileMetadata">
        <div className="section">
          <h2>Path</h2>
          {item?.path && <PathActions path={item.path} />}
          {item?.path && <PathTree path={item?.path} />}
        </div>
        <div className="section">
          <h2>Tags</h2>
          {item?.path && <Tags item={item} enableTagGeneration={true} />}
        </div>

        <div className="placeholder">
          <SkeletonTheme baseColor="#202020" highlightColor="#444">
            <Skeleton count={3} />
          </SkeletonTheme>
        </div>
        <div className="placeholder">
          <SkeletonTheme baseColor="#202020" highlightColor="#444">
            <Skeleton count={3} />
          </SkeletonTheme>
        </div>
      </div>
    );
  if (error) return <p>{error.message}</p>;
  return (
    <div className="FileMetadata">
      <div className="section">
        <h2>Path</h2>
        {item?.path && <PathActions path={item.path} />}
        {item?.path && <PathTree path={item?.path} />}
      </div>
      <div className="section">
        <h2>Tags</h2>
        {item?.path && <Tags item={item} enableTagGeneration={true} />}
      </div>
      <div className="section">
        <h2>Description</h2>
        <Description data={data} key={item.path} path={item.path} />
      </div>
      <div className="section">
        <h2
          onClick={() => {
            const copyContent = async (text: string) => {
              try {
                await navigator.clipboard.writeText(text);
                console.log('Content copied to clipboard');
              } catch (err) {
                console.error('Failed to copy: ', err);
              }
            };
            const allTags: string[] = [];
            if (data.extendedMetadata?.tags) {
              const tags = Object.values(data.extendedMetadata?.tags);
              allTags.push(...tags.flat());
            }
            console.log(allTags);
            const htmlString = allTags.join(', ');
            // convert html encoded string to plain text
            const plainText = decodeURIComponent(htmlString);

            copyContent(plainText);
          }}
        >
          Suggested Tags
        </h2>
        <div className={``}>
          {data.extendedMetadata?.tags &&
            Object.keys(data.extendedMetadata?.tags).map((category: string) => (
              <div className="tag-category" key={category}>
                <h3>{category}</h3>
                <div className="tag-list">
                  {data.extendedMetadata?.tags[category].map((tag: string) => (
                    <span
                      key={tag}
                      className="tag"
                      onClick={() => {
                        if (!canWrite) return; // chips are display-only for view-only visitors
                        async function createAssignment() {
                          await invoke(
                            'create-assignment',
                            [[item.path], tag, category, resultTagTime(item) ?? 0, false]
                          );
                          queryClient.invalidateQueries({
                            queryKey: ['metadata'],
                          });
                          queryClient.invalidateQueries({
                            queryKey: ['taxonomy'],
                          });
                        }
                        createAssignment();
                      }}
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              </div>
            ))}
        </div>
      </div>
      <div className="section">
        <h2>File Metadata</h2>
        <div className={``}>
          <InfoTable data={data.fileMetadata} />
        </div>
      </div>

      <GenerationInfo
        chunks={data.textChunks}
        jobs={
          canWrite && authToken
            ? { authToken, notify: (type, title, message) => libraryService.send({ type: 'ADD_TOAST', data: { type, title, message } }) }
            : undefined
        }
      />

      {item?.path && <Embeddings path={item.path} key={item.path} />}

      <div
        className="section action"
        onClick={() => {
          libraryService.send({
            type: 'SET_QUERY',
            data: { text: `hash:${data.hash}` },
          });
        }}
      >
        <h2>Hash</h2>
        {item?.path && data.hash}
      </div>
    </div>
  );
}
